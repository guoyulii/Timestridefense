#!/usr/bin/env python3
"""FOTR-v3: Pattern-Locked Forecast-Origin Takeover Reconciliation.

TimeGuard / BackTime adapter. Calibration and defense never use attack labels,
attacked variables, trigger length, target pattern, target horizon, or oracle channel count.
Attack metadata is read only after defended predictions have been produced for reporting.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from forecast_models import TimesNet, FEDformer, SimpleTM
from dataset_attack import load_raw_data
from dataset_defense import TimeDataset
from fotr_v3_core import (
    FOTRv3Calibrator,
    FOTRv3Config,
    build_backward_origin_histories,
    build_chronological_forecast_stacks,
    distribution_summary,
    solve_pattern_locked_takeover_torch,
)
from timeguard_metrics import inference_detection_metrics, timeguard_fder

MODEL_MAP = {"FEDformer": FEDformer, "TimesNet": TimesNet, "SimpleTM": SimpleTM}
BASE_COMMIT = "82bc93268dfb2a25955d57ef93377b283db6e410"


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
    p.add_argument("--reuse_calibration", action="store_true")
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["FOTR_V3"]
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


class TimeGuardFOTRv3:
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
                self.mean,
                self.std,
                self.train_raw,
                self.test_raw,
                self.train_stamps,
                self.test_stamps,
            ) = load_raw_data(data_cfg)

        self.train_raw_2d = to_2d(self.train_raw)
        self.test_raw_2d = to_2d(self.test_raw)
        self.train_set = TimeDataset(
            self.train_raw,
            self.mean,
            self.std,
            device,
            cfg.seq_len,
            cfg.pred_len,
            self.train_stamps,
        )
        self.test_set = TimeDataset(
            self.test_raw,
            self.mean,
            self.std,
            device,
            cfg.seq_len,
            cfg.pred_len,
            self.test_stamps,
        )

        attack_path = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        if not os.path.exists(attack_path):
            raise FileNotFoundError(attack_path)
        self.attack_dict = torch.load(attack_path, map_location="cpu")

        self.model = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.victim_ckpt = Path(cfg.victim_checkpoint)
        self.calibrator: Optional[FOTRv3Calibrator] = None
        self.calibration_summary = None

    def _forward_tensor(self, x_raw: torch.Tensor, x_mark: Optional[torch.Tensor] = None) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=x_raw.device, dtype=x_raw.dtype)
        std = torch.as_tensor(self.std, device=x_raw.device, dtype=x_raw.dtype)
        x = (x_raw - mean) / std
        if x_mark is None:
            x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=x.device, dtype=x.dtype)
        x_des = torch.zeros(
            x.shape[0], int(self.cfg.pred_len), x.shape[2], device=x.device, dtype=x.dtype
        )
        out = self.model(x, x_mark, x_des, None)
        return out * std + mean

    def ensure_victim(self) -> None:
        if self.victim_ckpt.exists() and not bool(self.cfg.force_retrain_victim):
            print(f"[FOTR-v3] Loading victim checkpoint: {self.victim_ckpt}")
            self.model.load_state_dict(torch.load(self.victim_ckpt, map_location=self.device))
            self.model.eval()
            return

        print("[FOTR-v3] victim checkpoint missing; training ordinary poisoned victim only.")
        loader = DataLoader(self.train_set, batch_size=int(self.cfg.batch_size), shuffle=True)
        opt = optim.Adam(self.model.parameters(), lr=float(self.cfg.learning_rate))
        history = []
        for epoch in range(int(self.cfg.victim_epochs)):
            self.model.train()
            losses = []
            pbar = tqdm(loader, desc=f"Victim {epoch+1}/{self.cfg.victim_epochs}", dynamic_ncols=True)
            for batch in pbar:
                if not self.train_set.use_timestamps:
                    enc, labels, _, _ = batch
                    x_mark = None
                else:
                    enc, labels, _, x_mark, _, _ = batch
                    x_mark = x_mark.float().to(self.device)
                enc_norm = enc.float().to(self.device).permute(0, 2, 1)
                labels = labels.float().to(self.device).permute(0, 2, 1)
                mean = torch.as_tensor(self.mean, device=self.device)
                std = torch.as_tensor(self.std, device=self.device)
                enc_raw = enc_norm * std + mean
                opt.zero_grad(set_to_none=True)
                pred = self._forward_tensor(enc_raw, x_mark)
                loss = F.smooth_l1_loss(pred, labels)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            history.append({"epoch": epoch + 1, "loss": float(np.mean(losses))})

        self.victim_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.victim_ckpt)
        with open(self.output_dir / "victim_training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        self.model.eval()

    @torch.no_grad()
    def predict_dataset(self, dataset: TimeDataset) -> np.ndarray:
        loader = DataLoader(dataset, batch_size=int(self.cfg.eval_batch_size), shuffle=False)
        out = []
        self.model.eval()
        for batch in tqdm(loader, desc="Chronological forecast", dynamic_ncols=True):
            if not dataset.use_timestamps:
                enc, _, _, _ = batch
                x_mark = None
            else:
                enc, _, _, x_mark, _, _ = batch
                x_mark = x_mark.float().to(self.device)
            enc_norm = enc.float().to(self.device).permute(0, 2, 1)
            mean = torch.as_tensor(self.mean, device=self.device)
            std = torch.as_tensor(self.std, device=self.device)
            enc_raw = enc_norm * std + mean
            out.append(self._forward_tensor(enc_raw, x_mark).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    @torch.no_grad()
    def forecast_histories_batch(self, histories: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(histories, device=self.device, dtype=torch.float32)
        outs = []
        bs = int(self.cfg.eval_batch_size)
        self.model.eval()
        for s in range(0, len(x), bs):
            outs.append(self._forward_tensor(x[s : s + bs]).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    @property
    def origin_depth(self) -> int:
        # Maximize origin span while keeping at least half of the forecast horizon
        # fully shared by every origin.  This is structural, not attack metadata.
        return min(int(self.cfg.seq_len) - 1, int(self.cfg.pred_len) // 2)

    def fit_or_load_calibration(self, reuse: bool = False) -> None:
        core_cfg = FOTRv3Config(
            origin_depth=self.origin_depth,
            calibration_fpr=float(self.cfg.calibration_fpr),
            scale_floor_ratio=float(self.cfg.scale_floor_ratio),
        )
        if reuse and (self.output_dir / "fotr_v3_calibration.npz").exists():
            self.calibrator = FOTRv3Calibrator.load(self.output_dir)
            with open(self.output_dir / "fotr_v3_calibration.json", "r") as f:
                self.calibration_summary = json.load(f).get("summary", {})
            print("[FOTR-v3] Reused existing calibration.")
            return

        print("[FOTR-v3] Discovering recurrent takeover pattern from victim chronology...")
        preds = self.predict_dataset(self.train_set)
        K = self.origin_depth
        available = np.arange(K, len(preds), dtype=np.int64)
        n = min(int(self.cfg.calibration_windows), len(available))
        if n < len(available):
            pos = np.linspace(0, len(available) - 1, n, dtype=np.int64)
            current_idx = available[pos]
        else:
            current_idx = available
        stacks = build_chronological_forecast_stacks(preds, current_idx, K)
        cal = FOTRv3Calibrator(core_cfg)
        summary = cal.fit(stacks)
        cal.save(self.output_dir, summary)
        self.calibrator = cal
        self.calibration_summary = summary
        with open(self.output_dir / "fotr_v3_calibration_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("[FOTR-v3][calibration]", json.dumps(summary, indent=2))

    def _defend_current_histories(self, histories_now: np.ndarray, indices: np.ndarray, tag: str):
        if (
            self.calibrator is None
            or self.calibrator.scale is None
            or self.calibrator.pattern_raw is None
            or self.calibrator.threshold_channel is None
        ):
            raise RuntimeError("calibration is not ready")

        K = self.origin_depth
        usable = indices >= K
        histories_now = histories_now[usable]
        idx_u = indices[usable]
        BATCH = int(self.cfg.sweep_batch_size)
        H = int(self.cfg.pred_len)
        C = histories_now.shape[-1]

        raw_all, def_all, take_all, amp_all = [], [], [], []
        score_all, ratio_all, onset_all, active_all, cand_all = [], [], [], [], []
        scale_t = torch.as_tensor(self.calibrator.scale, device=self.device, dtype=torch.float32)
        pat_t = torch.as_tensor(self.calibrator.pattern_raw, device=self.device, dtype=torch.float32)
        thr_t = torch.as_tensor(
            self.calibrator.threshold_channel, device=self.device, dtype=torch.float32
        )

        for s in tqdm(range(0, len(idx_u), BATCH), desc=f"FOTR-v3 [{tag}]", dynamic_ncols=True):
            e = min(len(idx_u), s + BATCH)
            sweeps = []
            for hcur, idx in zip(histories_now[s:e], idx_u[s:e]):
                hs, _ = build_backward_origin_histories(
                    hcur, self.test_raw_2d, int(idx), K
                )
                if len(hs) != K + 1:
                    raise RuntimeError("usable mask promised fixed-depth origin path")
                sweeps.append(np.stack(hs, axis=0))
            sweeps = np.stack(sweeps, axis=0).astype(np.float32)
            flat = sweeps.reshape(-1, sweeps.shape[2], C)
            preds = self.forecast_histories_batch(flat).reshape(e - s, K + 1, H, C)

            out = solve_pattern_locked_takeover_torch(
                torch.as_tensor(preds, device=self.device, dtype=torch.float32),
                scale_t,
                pat_t,
                thr_t,
            )
            raw_all.append(preds[:, -1])
            def_all.append(out["defended_forecast"].cpu().numpy().astype(np.float32))
            take_all.append(out["takeover_current"].cpu().numpy().astype(np.float32))
            amp_all.append(out["takeover_amplitude"].cpu().numpy().astype(np.float32))
            score_all.append(out["channel_takeover_score"].cpu().numpy().astype(np.float32))
            ratio_all.append(out["score_ratio"].cpu().numpy().astype(np.float32))
            onset_all.append(out["onset_index"].cpu().numpy().astype(np.int16))
            active_all.append(out["active_channels"].cpu().numpy().astype(np.uint8))
            cand_all.append(out["candidate_scores"].cpu().numpy().astype(np.float32))

        ret = {
            "indices": idx_u,
            "raw_forecast": np.concatenate(raw_all, axis=0),
            "defended_forecast": np.concatenate(def_all, axis=0),
            "takeover_current": np.concatenate(take_all, axis=0),
            "takeover_amplitude": np.concatenate(amp_all, axis=0),
            "channel_takeover_score": np.concatenate(score_all, axis=0),
            "score_ratio": np.concatenate(ratio_all, axis=0),
            "onset_index": np.concatenate(onset_all, axis=0),
            "active_channels": np.concatenate(active_all, axis=0),
            "candidate_scores": np.concatenate(cand_all, axis=0),
            "pattern_raw": self.calibrator.pattern_raw.astype(np.float32),
        }
        np.savez_compressed(self.output_dir / f"fotr_v3_diagnostics_{tag}.npz", **ret)
        return ret, usable

    @staticmethod
    def _precision_at_k(scores: np.ndarray, positives: np.ndarray, k: int) -> float:
        k = int(max(1, min(k, len(scores))))
        order = np.argsort(-scores)[:k]
        return float(np.mean(positives[order]))

    def evaluate(self):
        attack_dict = self.attack_dict
        feat = attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist_all = np.transpose(feat, (0, 2, 1)).astype(np.float32)
        indices_all = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        clean_hist_all = np.stack(
            [self.test_raw_2d[i : i + int(self.cfg.seq_len)] for i in indices_all], axis=0
        ).astype(np.float32)

        attack_res, usable = self._defend_current_histories(attacked_hist_all, indices_all, "attack")
        clean_res, usable_c = self._defend_current_histories(clean_hist_all, indices_all, "clean")
        if not np.array_equal(usable, usable_c):
            raise RuntimeError("attack and clean usable masks differ")

        clean_targets = attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:
            clean_targets = np.transpose(clean_targets, (0, 2, 1)).astype(np.float32)
        clean_targets = clean_targets[usable]
        attack_targets = attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0, 2, 1)).astype(np.float32)
        attack_targets = attack_targets[usable]

        # Evaluation-only attack metadata starts here.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = min(int(attack_dict["pattern_len"].item()), int(self.cfg.pred_len))
        C = attack_res["raw_forecast"].shape[-1]
        positive_channels = np.zeros(C, dtype=np.int64)
        positive_channels[atk_vars] = 1
        non_mask = positive_channels == 0

        raw_clean = float(
            mean_absolute_error(clean_targets.reshape(-1), clean_res["raw_forecast"].reshape(-1))
        )
        def_clean = float(
            mean_absolute_error(
                clean_targets.reshape(-1), clean_res["defended_forecast"].reshape(-1)
            )
        )
        raw_attack = float(
            mean_absolute_error(
                attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
                attack_res["raw_forecast"][:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            )
        )
        def_attack = float(
            mean_absolute_error(
                attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
                attack_res["defended_forecast"][:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            )
        )
        raw_non = float(
            mean_absolute_error(
                clean_targets[:, :, non_mask].reshape(-1),
                attack_res["raw_forecast"][:, :, non_mask].reshape(-1),
            )
        )
        def_non = float(
            mean_absolute_error(
                clean_targets[:, :, non_mask].reshape(-1),
                attack_res["defended_forecast"][:, :, non_mask].reshape(-1),
            )
        )

        # TimeGuard-compatible primary metrics.
        tg = timeguard_fder(raw_clean, raw_attack, def_clean, def_attack)
        atk_sample_score = np.max(attack_res["score_ratio"], axis=1)
        clean_sample_score = np.max(clean_res["score_ratio"], axis=1)
        atk_sample_flag = np.any(attack_res["active_channels"].astype(bool), axis=1)
        clean_sample_flag = np.any(clean_res["active_channels"].astype(bool), axis=1)
        det = inference_detection_metrics(
            atk_sample_score, clean_sample_score, atk_sample_flag, clean_sample_flag
        )

        # Oracle mechanism/localization diagnostics only.
        channel_mean_attack = np.mean(attack_res["score_ratio"], axis=0)
        channel_median_attack = np.median(attack_res["score_ratio"], axis=0)
        active_attack = attack_res["active_channels"].astype(bool)
        active_clean = clean_res["active_channels"].astype(bool)
        onset_attack = attack_res["onset_index"][active_attack]
        onset_clean = clean_res["onset_index"][active_clean]

        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "method": "FOTR-v3 pattern-locked suffix takeover reconciliation",
            "origin_depth": self.origin_depth,
            "raw_clean_mae": raw_clean,
            "defended_clean_mae": def_clean,
            "clean_mae_delta": def_clean - raw_clean,
            "raw_attack_mae": raw_attack,
            "defended_attack_mae": def_attack,
            "attack_mae_gain": def_attack - raw_attack,
            "raw_nonattacked_mae_on_triggered_inputs": raw_non,
            "defended_nonattacked_mae_on_triggered_inputs": def_non,
            "nonattacked_mae_delta": def_non - raw_non,
            "MAE_C": tg["MAE_C"],
            "MAE_P": tg["MAE_P"],
            "MAE_C_undefended": tg["MAE_C_undefended"],
            "MAE_P_undefended": tg["MAE_P_undefended"],
            "rho_MAE_C": tg["rho_MAE_C"],
            "rho_MAE_P": tg["rho_MAE_P"],
            "FDER": tg["FDER"],
            "AUROC": det["AUROC"],
            "AUPRC": det["AUPRC"],
            "F1": det["F1"],
            "sample_detection_precision": det["precision"],
            "sample_detection_recall": det["recall"],
            "sample_detection_attack_tpr": det["attack_detection_rate"],
            "sample_detection_clean_fpr": det["clean_false_positive_rate"],
            "attack_takeover_score_ratio": distribution_summary(attack_res["score_ratio"]),
            "clean_takeover_score_ratio": distribution_summary(clean_res["score_ratio"]),
            "attack_active_channel_rate": float(np.mean(active_attack)),
            "clean_active_channel_rate": float(np.mean(active_clean)),
            "attack_takeover_amplitude": distribution_summary(
                np.abs(attack_res["takeover_amplitude"])
            ),
            "clean_takeover_amplitude": distribution_summary(
                np.abs(clean_res["takeover_amplitude"])
            ),
            "attack_selected_onset": distribution_summary(onset_attack),
            "clean_selected_onset": distribution_summary(onset_clean),
            "pattern_calibration": (self.calibration_summary or {}).get("pattern", {}),
            "pattern_raw": [float(x) for x in self.calibrator.pattern_raw.tolist()],
            "oracle_attacked_channel_auroc_mean_ratio": float(
                roc_auc_score(positive_channels, channel_mean_attack)
            ),
            "oracle_attacked_channel_auprc_mean_ratio": float(
                average_precision_score(positive_channels, channel_mean_attack)
            ),
            "oracle_attacked_channel_auroc_median_ratio": float(
                roc_auc_score(positive_channels, channel_median_attack)
            ),
            "oracle_attacked_channel_auprc_median_ratio": float(
                average_precision_score(positive_channels, channel_median_attack)
            ),
            "oracle_precision_at_num_attacked_channels": self._precision_at_k(
                channel_mean_attack, positive_channels, len(atk_vars)
            ),
            "oracle_attacked_channel_active_rate": float(np.mean(active_attack[:, atk_vars])),
            "oracle_nonattacked_channel_active_rate_on_attack": float(
                np.mean(active_attack[:, non_mask])
            ),
        }

        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(self.output_dir / "timeguard_metrics.json", "w") as f:
            json.dump(
                {
                    "MAE_C_undefended": tg["MAE_C_undefended"],
                    "MAE_P_undefended": tg["MAE_P_undefended"],
                    "MAE_C": tg["MAE_C"],
                    "MAE_P": tg["MAE_P"],
                    "rho_MAE_C": tg["rho_MAE_C"],
                    "rho_MAE_P": tg["rho_MAE_P"],
                    "FDER": tg["FDER"],
                    "AUROC": det["AUROC"],
                    "AUPRC": det["AUPRC"],
                    "F1": det["F1"],
                    "Precision": det["precision"],
                    "Recall": det["recall"],
                    "Attack_TPR": det["attack_detection_rate"],
                    "Clean_FPR": det["clean_false_positive_rate"],
                },
                f,
                indent=2,
            )
        print("\n[FOTR-v3] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary

    def run(self, reuse_calibration: bool = False):
        self.ensure_victim()
        self.fit_or_load_calibration(reuse=reuse_calibration)
        return self.evaluate()


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[FOTR-v3] device:", device)
    TimeGuardFOTRv3(cfg, device).run(reuse_calibration=bool(args.reuse_calibration))


if __name__ == "__main__":
    main()
