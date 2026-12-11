#!/usr/bin/env python3
"""FOReL: Forecast-Origin Counterfactual Relabeling.

Pipeline
--------
1. Load/train the ordinary poisoned victim as a scout.
2. Score forecast-origin takeover over the poisoned training chronology.
3. Identify channels with persistent recurrent takeover without attacked-channel count.
4. Reconstruct target counterfactuals from origins strictly before takeover.
5. Preserve the poisoned/triggered inputs but replace inconsistent target supervision.
6. Discard poisoned parameters and train a fresh forecaster for the full schedule.
7. Open attack-test metadata only after the fresh checkpoint is fixed.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import mean_absolute_error
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from forecast_models import TimesNet, FEDformer, SimpleTM
from dataset_attack import load_raw_data
from dataset_defense import TimeDataset

from forel_core import (
    best_suffix_exposure_numpy,
    build_chronological_forecast_stacks,
    build_relabel_mask,
    counterfactual_from_pre_onset,
    distribution_summary,
    estimate_disagreement_scale,
    robust_cell_thresholds,
    robust_score_z,
    select_persistent_channels,
)
from forel_dataset import RelabeledTimeDataset
from timeguard_metrics import timeguard_fder

MODEL_MAP = {"FEDformer": FEDformer, "TimesNet": TimesNet, "SimpleTM": SimpleTM}
BASE_COMMIT = "1e2b636"


def seed_torch(seed: int = 1) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def to_2d(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw)
    if raw.ndim == 3:
        return raw[:, :, 0].astype(np.float32)
    return raw.astype(np.float32)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--defense_config_path", required=True)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--reuse_reconstruction", action="store_true")
    p.add_argument("--reuse_retrained", action="store_true")
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["FOREL"]
    cfg["Dataset"] = default["Dataset"][cfg["dataset"]]
    cfg["Model"] = default["Model"][cfg["model_name"]]
    cfg["Model"]["c_out"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["enc_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["dec_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["token_len"] = cfg["token_len"]
    cfg["Model"]["seq_len"] = cfg["seq_len"]
    cfg["Model"]["label_len"] = cfg["label_len"]
    cfg["Model"]["pred_len"] = cfg["pred_len"]
    return edict(cfg)


class TimeGuardFOReL:
    def __init__(self, cfg, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        data_cfg = edict(cfg.Dataset.copy())
        data_cfg.data_filename = os.path.join(cfg.attack_save_folder, "poisoned_dataset.csv")
        if not os.path.exists(data_cfg.data_filename):
            raise FileNotFoundError(data_cfg.data_filename)

        if not data_cfg.use_timestamps:
            self.mean, self.std, self.train_raw, self.test_raw = load_raw_data(data_cfg)
            self.train_stamps = self.test_stamps = None
        else:
            (
                self.mean, self.std, self.train_raw, self.test_raw,
                self.train_stamps, self.test_stamps,
            ) = load_raw_data(data_cfg)

        self.train_raw_2d = to_2d(self.train_raw)
        self.test_raw_2d = to_2d(self.test_raw)
        self.train_set = TimeDataset(
            self.train_raw, self.mean, self.std, device,
            cfg.seq_len, cfg.pred_len, self.train_stamps,
        )
        self.test_set = TimeDataset(
            self.test_raw, self.mean, self.std, device,
            cfg.seq_len, cfg.pred_len, self.test_stamps,
        )

        self.scout = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.scout_ckpt = Path(cfg.scout_checkpoint)
        self.retrained_ckpt = self.output_dir / "forel_retrained.pth"

        self.attack_path = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        if not os.path.exists(self.attack_path):
            raise FileNotFoundError(self.attack_path)

        self.reconstruction_path = self.output_dir / "forel_reconstruction.npz"
        self.summary_path = self.output_dir / "forel_reconstruction_summary.json"

        self.channel_ids: Optional[np.ndarray] = None
        self.correction_mask: Optional[np.ndarray] = None
        self.correction_value: Optional[np.ndarray] = None
        self.reconstruction_summary: Dict[str, object] = {}
        self.model = None

    @property
    def origin_depth(self) -> int:
        # Maximize the backward span while keeping at least half of the current
        # forecast horizon jointly visible from the earliest origin.
        return min(int(self.cfg.seq_len) - 1, int(self.cfg.pred_len) // 2)

    def _forward(self, model, x_raw, x_mark=None):
        mean = torch.as_tensor(self.mean, device=x_raw.device, dtype=x_raw.dtype)
        std = torch.as_tensor(self.std, device=x_raw.device, dtype=x_raw.dtype)
        x = (x_raw - mean) / std
        if x_mark is None:
            x_mark = torch.zeros(
                x.shape[0], x.shape[1], 4, device=x.device, dtype=x.dtype
            )
        x_des = torch.zeros(
            x.shape[0], int(self.cfg.pred_len), x.shape[2],
            device=x.device, dtype=x.dtype,
        )
        out = model(x, x_mark, x_des, None)
        return out * std + mean

    def ensure_scout(self) -> None:
        if self.scout_ckpt.exists() and not bool(self.cfg.force_retrain_scout):
            print(f"[FOReL] Loading poisoned scout: {self.scout_ckpt}")
            self.scout.load_state_dict(
                torch.load(self.scout_ckpt, map_location=self.device)
            )
            self.scout.eval()
            return

        print("[FOReL] Scout missing; training ordinary poisoned forecaster.")
        loader = DataLoader(
            self.train_set, batch_size=int(self.cfg.batch_size),
            shuffle=True, num_workers=0,
        )
        opt = optim.Adam(self.scout.parameters(), lr=float(self.cfg.learning_rate))
        history = []
        for epoch in range(1, int(self.cfg.scout_epochs)+1):
            self.scout.train()
            losses = []
            pbar = tqdm(
                loader,
                desc=f"Scout {epoch}/{self.cfg.scout_epochs}",
                dynamic_ncols=True,
            )
            for batch in pbar:
                if not self.train_set.use_timestamps:
                    enc, labels, _, _ = batch
                    x_mark = None
                else:
                    enc, labels, _, x_mark, _, _ = batch
                    x_mark = x_mark.float().to(self.device)
                enc_norm = enc.float().to(self.device).permute(0,2,1)
                labels = labels.float().to(self.device).permute(0,2,1)
                mean = torch.as_tensor(self.mean, device=self.device)
                std = torch.as_tensor(self.std, device=self.device)
                enc_raw = enc_norm * std + mean
                opt.zero_grad(set_to_none=True)
                pred = self._forward(self.scout, enc_raw, x_mark)
                loss = F.smooth_l1_loss(pred, labels)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            history.append({"epoch": epoch, "loss": float(np.mean(losses))})

        self.scout_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.scout.state_dict(), self.scout_ckpt)
        with open(self.output_dir / "forel_scout_history.json", "w") as f:
            json.dump(history, f, indent=2)
        self.scout.eval()

    @torch.no_grad()
    def predict_dataset(self, model, dataset: TimeDataset) -> np.ndarray:
        loader = DataLoader(
            dataset, batch_size=int(self.cfg.eval_batch_size),
            shuffle=False, num_workers=0,
        )
        outs = []
        model.eval()
        for batch in tqdm(loader, desc="Chronological scout forecast", dynamic_ncols=True):
            if not dataset.use_timestamps:
                enc, _, _, _ = batch
                x_mark = None
            else:
                enc, _, _, x_mark, _, _ = batch
                x_mark = x_mark.float().to(self.device)
            enc_norm = enc.float().to(self.device).permute(0,2,1)
            mean = torch.as_tensor(self.mean, device=self.device)
            std = torch.as_tensor(self.std, device=self.device)
            enc_raw = enc_norm * std + mean
            outs.append(self._forward(model, enc_raw, x_mark).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def _target_chunk(self, indices: np.ndarray, channel_ids: np.ndarray) -> np.ndarray:
        L, H = int(self.cfg.seq_len), int(self.cfg.pred_len)
        return np.stack(
            [
                self.train_raw_2d[int(i)+L:int(i)+L+H, channel_ids]
                for i in indices
            ],
            axis=0,
        ).astype(np.float32)

    def build_or_load_reconstruction(self, reuse: bool = False) -> None:
        if reuse and self.reconstruction_path.exists() and self.summary_path.exists():
            a = np.load(self.reconstruction_path)
            self.channel_ids = a["channel_ids"].astype(np.int64)
            self.correction_mask = a["correction_mask"].astype(np.uint8)
            self.correction_value = a["correction_value"].astype(np.float32)
            self.reconstruction_summary = json.load(open(self.summary_path, "r"))
            print("[FOReL] Reused counterfactual reconstruction bank.")
            return

        print("[FOReL] Stage I: origin localization and counterfactual reconstruction.")
        preds = self.predict_dataset(self.scout, self.train_set)
        N, H, C = preds.shape
        K = self.origin_depth
        available = np.arange(K, N, dtype=np.int64)

        # Robust normal cross-origin scale. No assumed-clean external set is required.
        cal_n = min(int(self.cfg.scale_windows), len(available))
        pos = np.linspace(0, len(available)-1, cal_n, dtype=np.int64)
        cal_idx = available[pos]
        cal_stacks = build_chronological_forecast_stacks(preds, cal_idx, K)
        scale = estimate_disagreement_scale(
            cal_stacks, floor_ratio=float(self.cfg.scale_floor_ratio)
        )

        score_bank = np.full((N,C), np.nan, dtype=np.float32)
        onset_bank = np.full((N,C), -1, dtype=np.int16)
        chunk = int(self.cfg.exposure_chunk_size)
        for s in tqdm(
            range(0, len(available), chunk),
            desc="Forecast-origin exposure",
            dynamic_ncols=True,
        ):
            idx = available[s:s+chunk]
            stacks = build_chronological_forecast_stacks(preds, idx, K)
            score, _, onset = best_suffix_exposure_numpy(stacks, scale)
            score_bank[idx] = score
            onset_bank[idx] = onset

        score_z_valid, score_med, score_scale = robust_score_z(score_bank[available])
        score_z = np.full_like(score_bank, np.nan, dtype=np.float32)
        score_z[available] = score_z_valid

        # Persistently attacked channels are selected from repeated exposure, not from
        # a brittle requirement that each poisoned window independently crosses a cutoff.
        persist = select_persistent_channels(
            score_z_valid,
            statistical_fpr=float(self.cfg.statistical_fpr),
        )
        channel_ids = np.where(persist["selected"].astype(bool))[0].astype(np.int64)
        if len(channel_ids) == 0:
            raise RuntimeError(
                "FOReL selected no persistent channels. Inspect exposure statistics; "
                "do not silently fall back to oracle/top-k channel selection."
            )
        print(f"[FOReL] persistent channels: {len(channel_ids)}/{C}")

        S = len(channel_ids)
        cf = np.full((N,H,S), np.nan, dtype=np.float32)
        unc = np.full((N,H,S), np.nan, dtype=np.float32)
        support = np.zeros((N,H,S), dtype=np.uint8)

        # Same-channel, same-absolute-future counterfactual teacher. Only origins before
        # the estimated takeover onset are admitted.
        for s in tqdm(
            range(0, len(available), chunk),
            desc="Pre-takeover counterfactuals",
            dynamic_ncols=True,
        ):
            idx = available[s:s+chunk]
            stacks = build_chronological_forecast_stacks(preds, idx, K)
            out = counterfactual_from_pre_onset(
                stacks,
                onset_bank[idx],
                channel_ids,
                min_support=int(self.cfg.min_counterfactual_support),
            )
            cf[idx] = out["counterfactual"]
            unc[idx] = out["uncertainty"]
            support[idx] = out["support"]

        valid = np.isfinite(cf) & (
            support >= int(self.cfg.min_counterfactual_support)
        )
        observed = np.full((N,H,S), np.nan, dtype=np.float32)
        for s in range(0, len(available), chunk):
            idx = available[s:s+chunk]
            observed[idx] = self._target_chunk(idx, channel_ids)

        residual = np.abs(observed - cf)
        residual_thr = robust_cell_thresholds(
            residual[available], valid[available],
            statistical_fpr=float(self.cfg.statistical_fpr),
        )
        uncertainty_thr = robust_cell_thresholds(
            unc[available], valid[available],
            statistical_fpr=float(self.cfg.statistical_fpr),
        )

        relabel = build_relabel_mask(
            observed,
            cf,
            unc,
            valid,
            residual_thr,
            uncertainty_thr,
        )
        correction_mask = relabel["mask"]
        correction_value = np.where(
            correction_mask.astype(bool), cf, 0.0
        ).astype(np.float32)
        correction_mask[:K] = 0
        correction_value[:K] = 0.0

        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "method": "FOReL forecast-origin counterfactual relabeling",
            "origin_depth": int(K),
            "num_training_windows": int(N),
            "num_channels": int(C),
            "statistical_fpr": float(self.cfg.statistical_fpr),
            "persistent_channel_count": int(len(channel_ids)),
            "persistent_channel_rate": float(len(channel_ids)/C),
            "persistent_channel_ids": [int(x) for x in channel_ids.tolist()],
            "persistent_z_threshold": float(persist["threshold"]),
            "persistent_z": distribution_summary(persist["persistent_z"]),
            "first_half_tail": distribution_summary(persist["first_half_tail"]),
            "second_half_tail": distribution_summary(persist["second_half_tail"]),
            "window_exposure_score": distribution_summary(score_bank[available]),
            "window_exposure_z": distribution_summary(score_z_valid),
            "counterfactual_support": distribution_summary(
                support[available][valid[available]]
            ),
            "counterfactual_uncertainty": distribution_summary(
                unc[available][valid[available]]
            ),
            "target_counterfactual_residual": distribution_summary(
                residual[available][valid[available]]
            ),
            "residual_threshold": distribution_summary(residual_thr),
            "uncertainty_threshold": distribution_summary(uncertainty_thr),
            "relabel_event_count": int(np.sum(relabel["event"][available])),
            "relabel_event_rate_within_persistent_channels": float(
                np.mean(relabel["event"][available])
            ),
            "corrected_target_cell_count": int(np.sum(correction_mask[available])),
            "corrected_target_cell_rate_within_persistent_channels": float(
                np.mean(correction_mask[available])
            ),
            "score_robust_center": distribution_summary(score_med),
            "score_robust_scale": distribution_summary(score_scale),
        }

        np.savez_compressed(
            self.reconstruction_path,
            channel_ids=channel_ids,
            correction_mask=correction_mask.astype(np.uint8),
            correction_value=correction_value.astype(np.float16),
            score_z=score_z.astype(np.float16),
            onset_index=onset_bank.astype(np.int16),
            persistent_z=np.asarray(persist["persistent_z"], dtype=np.float32),
            residual_threshold=residual_thr.astype(np.float32),
            uncertainty_threshold=uncertainty_thr.astype(np.float32),
        )
        with open(self.summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        self.channel_ids = channel_ids
        self.correction_mask = correction_mask
        self.correction_value = correction_value
        self.reconstruction_summary = summary
        print("[FOReL][reconstruction]\n" + json.dumps(summary, indent=2))

    def train_fresh(self) -> None:
        if self.channel_ids is None or self.correction_mask is None or self.correction_value is None:
            raise RuntimeError("reconstruction bank not ready")

        corrected_set = RelabeledTimeDataset(
            self.train_set,
            self.channel_ids,
            self.correction_mask,
            self.correction_value,
        )

        # Discard poisoned scout parameters completely.
        seed_torch(int(self.cfg.seed))
        model = MODEL_MAP[self.cfg.model_name](self.cfg.Model).to(self.device)
        opt = optim.Adam(model.parameters(), lr=float(self.cfg.learning_rate))
        loader = DataLoader(
            corrected_set,
            batch_size=int(self.cfg.batch_size),
            shuffle=True,
            num_workers=0,
        )

        history = []
        for epoch in range(1, int(self.cfg.retrain_epochs)+1):
            model.train()
            losses = []
            pbar = tqdm(
                loader,
                desc=f"FOReL full retrain {epoch}/{self.cfg.retrain_epochs}",
                dynamic_ncols=True,
            )
            for batch in pbar:
                if not corrected_set.use_timestamps:
                    enc, labels, _, _ = batch
                    x_mark = None
                else:
                    enc, labels, _, x_mark, _, _ = batch
                    x_mark = x_mark.float().to(self.device)
                enc_norm = enc.float().to(self.device).permute(0,2,1)
                labels = labels.float().to(self.device).permute(0,2,1)
                mean = torch.as_tensor(self.mean, device=self.device)
                std = torch.as_tensor(self.std, device=self.device)
                enc_raw = enc_norm * std + mean

                opt.zero_grad(set_to_none=True)
                pred = self._forward(model, enc_raw, x_mark)
                loss = F.smooth_l1_loss(pred, labels)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            rec = {"epoch": epoch, "loss": float(np.mean(losses))}
            history.append(rec)
            print("[FOReL][train]", rec)

        torch.save(model.state_dict(), self.retrained_ckpt)
        with open(self.output_dir / "forel_training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        self.model = model.eval()

    def load_retrained(self) -> None:
        if not self.retrained_ckpt.exists():
            raise FileNotFoundError(self.retrained_ckpt)
        self.model = MODEL_MAP[self.cfg.model_name](self.cfg.Model).to(self.device)
        self.model.load_state_dict(
            torch.load(self.retrained_ckpt, map_location=self.device)
        )
        self.model.eval()

    @torch.no_grad()
    def _predict_histories(self, model, histories, marks=None):
        x = torch.as_tensor(histories, device=self.device, dtype=torch.float32)
        mt = None if marks is None else torch.as_tensor(
            marks, device=self.device, dtype=torch.float32
        )
        outs = []
        bs = int(self.cfg.eval_batch_size)
        model.eval()
        for s in range(0, len(x), bs):
            xm = None if mt is None else mt[s:s+bs]
            outs.append(self._forward(model, x[s:s+bs], xm).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    @torch.no_grad()
    def evaluate(self):
        if self.model is None:
            raise RuntimeError("retrained model not ready")

        # Test attack metadata is opened only after the new checkpoint is fixed.
        attack_dict = torch.load(self.attack_path, map_location="cpu")

        feat = attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist = np.transpose(feat, (0,2,1)).astype(np.float32)
        indices = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        clean_hist = np.stack(
            [self.test_raw_2d[i:i+int(self.cfg.seq_len)] for i in indices],
            axis=0,
        ).astype(np.float32)

        marks = None
        if "input_stamps" in attack_dict:
            marks = attack_dict["input_stamps"].detach().cpu().numpy().astype(np.float32)

        raw_a = self._predict_histories(self.scout, attacked_hist, marks)
        raw_c = self._predict_histories(self.scout, clean_hist, marks)
        new_a = self._predict_histories(self.model, attacked_hist, marks)
        new_c = self._predict_histories(self.model, clean_hist, marks)

        clean_targets = attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:
            clean_targets = np.transpose(clean_targets, (0,2,1)).astype(np.float32)
        attack_targets = attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0,2,1)).astype(np.float32)

        # Evaluation-only attack metadata begins here.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = min(
            int(attack_dict["pattern_len"].item()),
            int(self.cfg.pred_len),
        )
        C = raw_a.shape[-1]
        non_mask = np.ones(C, dtype=bool)
        non_mask[atk_vars] = False

        raw_clean = float(mean_absolute_error(clean_targets.reshape(-1), raw_c.reshape(-1)))
        new_clean = float(mean_absolute_error(clean_targets.reshape(-1), new_c.reshape(-1)))
        raw_attack = float(mean_absolute_error(
            attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            raw_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
        ))
        new_attack = float(mean_absolute_error(
            attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            new_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
        ))
        raw_non = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1),
            raw_a[:, :, non_mask].reshape(-1),
        ))
        new_non = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1),
            new_a[:, :, non_mask].reshape(-1),
        ))

        tg = timeguard_fder(raw_clean, raw_attack, new_clean, new_attack)
        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "method": "FOReL forecast-origin counterfactual relabeling + full retraining",
            "raw_clean_mae": raw_clean,
            "retrained_clean_mae": new_clean,
            "clean_mae_delta": new_clean-raw_clean,
            "raw_attack_mae": raw_attack,
            "retrained_attack_mae": new_attack,
            "attack_mae_gain": new_attack-raw_attack,
            "raw_nonattacked_mae_on_triggered_inputs": raw_non,
            "retrained_nonattacked_mae_on_triggered_inputs": new_non,
            "nonattacked_mae_delta": new_non-raw_non,
            "MAE_C_undefended": tg["MAE_C_undefended"],
            "MAE_P_undefended": tg["MAE_P_undefended"],
            "MAE_C": tg["MAE_C"],
            "MAE_P": tg["MAE_P"],
            "rho_MAE_C": tg["rho_MAE_C"],
            "rho_MAE_P": tg["rho_MAE_P"],
            "FDER": tg["FDER"],
            "reconstruction": self.reconstruction_summary,
        }
        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(self.output_dir / "timeguard_metrics.json", "w") as f:
            json.dump(
                {k: summary[k] for k in [
                    "MAE_C_undefended", "MAE_P_undefended", "MAE_C", "MAE_P",
                    "rho_MAE_C", "rho_MAE_P", "FDER",
                ]},
                f, indent=2,
            )
        print("\n[FOReL] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary

    def run(self, reuse_reconstruction=False, reuse_retrained=False):
        self.ensure_scout()
        self.build_or_load_reconstruction(reuse=reuse_reconstruction)
        if reuse_retrained:
            self.load_retrained()
        else:
            self.train_fresh()
        return self.evaluate()


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[FOReL] device:", device)
    TimeGuardFOReL(cfg, device).run(
        reuse_reconstruction=bool(args.reuse_reconstruction),
        reuse_retrained=bool(args.reuse_retrained),
    )


if __name__ == "__main__":
    main()
