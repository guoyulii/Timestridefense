#!/usr/bin/env python3
"""FOTR-v2: Suffix Takeover Reconciliation for TimeGuard / BackTime.

Copy this file and fotr_v2_core.py into the TimeGuard repository root, then run:

  python defense_fotr_v2.py --defense_config_path configs/fotr_v2/FOTR_V2.yaml

Calibration and defense never use attack labels, attacked variables, trigger length,
target pattern, or target horizon.  Attack metadata is accessed only after all defended
predictions are complete to report official/oracle metrics.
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
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from forecast_models import TimesNet, FEDformer, SimpleTM
from dataset_attack import load_raw_data
from dataset_defense import TimeDataset
from fotr_v2_core import (
    FOTRv2Calibrator,
    FOTRv2Config,
    build_backward_origin_histories,
    build_chronological_forecast_stacks,
    distribution_summary,
    solve_suffix_takeover_torch,
)

MODEL_MAP = {"FEDformer": FEDformer, "TimesNet": TimesNet, "SimpleTM": SimpleTM}
BASE_COMMIT = "db001c5548a358b1db6fbd6dbd8a227d8a6182ea"


def timeguard_fder(mae_c_und, mae_p_und, mae_c, mae_p):
    """TimeGuard FDER; undefended backdoored victim is the reference."""
    eps = 1e-12
    rho_p = 1.0 - float(mae_p_und) / max(float(mae_p), eps)
    rho_c = 1.0 - float(mae_c_und) / max(float(mae_c), eps)
    fder = (max(0.0, rho_p) - max(0.0, rho_c) + 1.0) / 2.0
    return float(rho_p), float(rho_c), float(np.clip(fder, 0.0, 1.0))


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
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["FOTR_V2"]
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


class TimeGuardFOTRv2:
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
            (self.mean, self.std, self.train_raw, self.test_raw,
             self.train_stamps, self.test_stamps) = load_raw_data(data_cfg)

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

        attack_path = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        if not os.path.exists(attack_path):
            raise FileNotFoundError(attack_path)
        self.attack_dict = torch.load(attack_path, map_location="cpu")

        self.model = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.victim_ckpt = Path(cfg.victim_checkpoint)
        self.calibrator: Optional[FOTRv2Calibrator] = None

    def _forward_tensor(self, x_raw: torch.Tensor, x_mark: Optional[torch.Tensor] = None) -> torch.Tensor:
        mean = torch.as_tensor(self.mean, device=x_raw.device, dtype=x_raw.dtype)
        std = torch.as_tensor(self.std, device=x_raw.device, dtype=x_raw.dtype)
        x = (x_raw - mean) / std
        if x_mark is None:
            x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=x.device, dtype=x.dtype)
        x_des = torch.zeros(
            x.shape[0], int(self.cfg.pred_len), x.shape[2],
            device=x.device, dtype=x.dtype,
        )
        out = self.model(x, x_mark, x_des, None)
        return out * std + mean

    def ensure_victim(self) -> None:
        if self.victim_ckpt.exists() and not bool(self.cfg.force_retrain_victim):
            print(f"[FOTR-v2] Loading victim checkpoint: {self.victim_ckpt}")
            self.model.load_state_dict(torch.load(self.victim_ckpt, map_location=self.device))
            self.model.eval()
            return

        print("[FOTR-v2] victim checkpoint missing; training the ordinary poisoned victim only.")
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
            outs.append(self._forward_tensor(x[s:s + bs]).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def fit_or_load_calibration(self, reuse: bool = False) -> None:
        core_cfg = FOTRv2Config(
            sweep_depth=int(self.cfg.sweep_depth),
            calibration_fpr=float(self.cfg.calibration_fpr),
            scale_floor_ratio=float(self.cfg.scale_floor_ratio),
        )
        if reuse and (self.output_dir / "fotr_v2_calibration.npz").exists():
            self.calibrator = FOTRv2Calibrator.load(self.output_dir)
            print("[FOTR-v2] Reused existing calibration.")
            return

        print("[FOTR-v2] Building suffix-takeover calibration from victim chronology...")
        preds = self.predict_dataset(self.train_set)
        K = int(self.cfg.sweep_depth)
        available = np.arange(K, len(preds), dtype=np.int64)
        n = min(int(self.cfg.calibration_windows), len(available))
        if n < len(available):
            pos = np.linspace(0, len(available) - 1, n, dtype=np.int64)
            current_idx = available[pos]
        else:
            current_idx = available
        stacks = build_chronological_forecast_stacks(preds, current_idx, K)
        cal = FOTRv2Calibrator(core_cfg)
        summary = cal.fit(stacks)
        cal.save(self.output_dir, summary)
        self.calibrator = cal
        with open(self.output_dir / "fotr_v2_calibration_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("[FOTR-v2][calibration]", json.dumps(summary, indent=2))

    def _defend_current_histories(self, histories_now: np.ndarray, indices: np.ndarray, tag: str):
        if self.calibrator is None or self.calibrator.scale is None or self.calibrator.threshold_channel is None:
            raise RuntimeError("calibration is not ready")
        K = int(self.cfg.sweep_depth)
        usable = indices >= K
        histories_now = histories_now[usable]
        idx_u = indices[usable]
        BATCH = int(self.cfg.sweep_batch_size)
        H = int(self.cfg.pred_len)
        C = histories_now.shape[-1]

        raw_all, def_all, take_all = [], [], []
        chscore_all, onset_all, active_all, cand_all = [], [], [], []
        scale_t = torch.as_tensor(self.calibrator.scale, device=self.device, dtype=torch.float32)
        thr_t = torch.as_tensor(self.calibrator.threshold_channel, device=self.device, dtype=torch.float32)

        for s in tqdm(range(0, len(idx_u), BATCH), desc=f"FOTR-v2 [{tag}]", dynamic_ncols=True):
            e = min(len(idx_u), s + BATCH)
            sweeps = []
            for hcur, idx in zip(histories_now[s:e], idx_u[s:e]):
                hs, _ = build_backward_origin_histories(hcur, self.test_raw_2d, int(idx), K)
                if len(hs) != K + 1:
                    raise RuntimeError("usable mask promised fixed-depth origin sweep")
                sweeps.append(np.stack(hs, axis=0))
            sweeps = np.stack(sweeps, axis=0).astype(np.float32)
            flat = sweeps.reshape(-1, sweeps.shape[2], C)
            preds = self.forecast_histories_batch(flat).reshape(e - s, K + 1, H, C)

            out = solve_suffix_takeover_torch(
                torch.as_tensor(preds, device=self.device, dtype=torch.float32),
                scale_t,
                thr_t,
            )
            raw_all.append(preds[:, -1])
            def_all.append(out["defended_forecast"].cpu().numpy().astype(np.float32))
            take_all.append(out["takeover_current"].cpu().numpy().astype(np.float32))
            chscore_all.append(out["channel_takeover_score"].cpu().numpy().astype(np.float32))
            onset_all.append(out["onset_index"].cpu().numpy().astype(np.int16))
            active_all.append(out["active_channels"].cpu().numpy().astype(np.uint8))
            cand_all.append(out["candidate_scores"].cpu().numpy().astype(np.float32))

        ret = {
            "indices": idx_u,
            "raw_forecast": np.concatenate(raw_all, axis=0),
            "defended_forecast": np.concatenate(def_all, axis=0),
            "takeover_current": np.concatenate(take_all, axis=0),
            "channel_takeover_score": np.concatenate(chscore_all, axis=0),
            "onset_index": np.concatenate(onset_all, axis=0),
            "active_channels": np.concatenate(active_all, axis=0),
            "candidate_scores": np.concatenate(cand_all, axis=0),
        }
        np.savez_compressed(self.output_dir / f"fotr_v2_diagnostics_{tag}.npz", **ret)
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
        clean_hist_all = np.stack([
            self.test_raw_2d[i:i + int(self.cfg.seq_len)] for i in indices_all
        ], axis=0).astype(np.float32)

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

        # Evaluation-only attack metadata begins here.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = min(int(attack_dict["pattern_len"].item()), int(self.cfg.pred_len))
        C = attack_res["raw_forecast"].shape[-1]
        positive_channels = np.zeros(C, dtype=np.int64)
        positive_channels[atk_vars] = 1
        non_mask = positive_channels == 0

        raw_clean = float(mean_absolute_error(clean_targets.reshape(-1), clean_res["raw_forecast"].reshape(-1)))
        def_clean = float(mean_absolute_error(clean_targets.reshape(-1), clean_res["defended_forecast"].reshape(-1)))
        raw_attack = float(mean_absolute_error(
            attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            attack_res["raw_forecast"][:, :pattern_len, :][:, :, atk_vars].reshape(-1),
        ))
        def_attack = float(mean_absolute_error(
            attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            attack_res["defended_forecast"][:, :pattern_len, :][:, :, atk_vars].reshape(-1),
        ))
        raw_non = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1),
            attack_res["raw_forecast"][:, :, non_mask].reshape(-1),
        ))
        def_non = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1),
            attack_res["defended_forecast"][:, :, non_mask].reshape(-1),
        ))

        atk_sample_score = np.max(attack_res["channel_takeover_score"], axis=1)
        clean_sample_score = np.max(clean_res["channel_takeover_score"], axis=1)
        channel_mean_attack = np.mean(attack_res["channel_takeover_score"], axis=0)
        channel_median_attack = np.median(attack_res["channel_takeover_score"], axis=0)
        y_sample = np.concatenate([np.zeros(len(clean_sample_score)), np.ones(len(atk_sample_score))])
        s_sample = np.concatenate([clean_sample_score, atk_sample_score])

        # Use the defense's own calibrated decisions; do not fit an oracle F1 threshold.
        attack_sample_flag = np.any(attack_res["active_channels"].astype(bool), axis=1)
        clean_sample_flag = np.any(clean_res["active_channels"].astype(bool), axis=1)
        y_pred_sample = np.concatenate([clean_sample_flag, attack_sample_flag]).astype(np.int64)

        rho_mae_p, rho_mae_c, fder = timeguard_fder(
            raw_clean, raw_attack, def_clean, def_attack
        )

        active_attack = attack_res["active_channels"].astype(bool)
        active_clean = clean_res["active_channels"].astype(bool)
        onset_attack = attack_res["onset_index"][active_attack]
        onset_clean = clean_res["onset_index"][active_clean]

        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "method": "FOTR-v2 suffix takeover selection + debiased refit",
            "raw_clean_mae": raw_clean,
            "defended_clean_mae": def_clean,
            "clean_mae_delta": def_clean - raw_clean,
            "raw_attack_mae": raw_attack,
            "defended_attack_mae": def_attack,
            "attack_mae_gain": def_attack - raw_attack,
            "MAE_C": def_clean,
            "MAE_P": def_attack,
            "FDER": fder,
            "rho_MAE_C": rho_mae_c,
            "rho_MAE_P": rho_mae_p,
            "MAE_C_undefended": raw_clean,
            "MAE_P_undefended": raw_attack,
            "raw_nonattacked_mae_on_triggered_inputs": raw_non,
            "defended_nonattacked_mae_on_triggered_inputs": def_non,
            "nonattacked_mae_delta": def_non - raw_non,
            "attack_takeover_score": distribution_summary(attack_res["channel_takeover_score"]),
            "clean_takeover_score": distribution_summary(clean_res["channel_takeover_score"]),
            "attack_active_channel_rate": float(np.mean(active_attack)),
            "clean_active_channel_rate": float(np.mean(active_clean)),
            "attack_takeover_magnitude": distribution_summary(np.abs(attack_res["takeover_current"])),
            "clean_takeover_magnitude": distribution_summary(np.abs(clean_res["takeover_current"])),
            "attack_selected_onset": distribution_summary(onset_attack),
            "clean_selected_onset": distribution_summary(onset_clean),
            "oracle_sample_attack_vs_clean_auroc": float(roc_auc_score(y_sample, s_sample)),
            "oracle_sample_attack_vs_clean_auprc": float(average_precision_score(y_sample, s_sample)),
            "sample_detection_f1": float(f1_score(y_sample, y_pred_sample, zero_division=0)),
            "sample_detection_precision": float(precision_score(y_sample, y_pred_sample, zero_division=0)),
            "sample_detection_recall": float(recall_score(y_sample, y_pred_sample, zero_division=0)),
            "sample_detection_clean_fpr": float(np.mean(clean_sample_flag)),
            "sample_detection_attack_tpr": float(np.mean(attack_sample_flag)),
            "oracle_attacked_channel_auroc_mean_score": float(roc_auc_score(positive_channels, channel_mean_attack)),
            "oracle_attacked_channel_auprc_mean_score": float(average_precision_score(positive_channels, channel_mean_attack)),
            "oracle_attacked_channel_auroc_median_score": float(roc_auc_score(positive_channels, channel_median_attack)),
            "oracle_attacked_channel_auprc_median_score": float(average_precision_score(positive_channels, channel_median_attack)),
            "oracle_precision_at_num_attacked_channels": self._precision_at_k(
                channel_mean_attack, positive_channels, len(atk_vars)
            ),
            "oracle_attacked_channel_active_rate": float(np.mean(active_attack[:, atk_vars])),
            "oracle_nonattacked_channel_active_rate_on_attack": float(np.mean(active_attack[:, non_mask])),
        }

        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(self.output_dir / "timeguard_metrics.json", "w") as f:
            json.dump({
                "MAE_C_undefended": raw_clean,
                "MAE_P_undefended": raw_attack,
                "MAE_C": def_clean,
                "MAE_P": def_attack,
                "rho_MAE_C": rho_mae_c,
                "rho_MAE_P": rho_mae_p,
                "FDER": fder,
                "AUROC": summary["oracle_sample_attack_vs_clean_auroc"],
                "F1": summary["sample_detection_f1"],
            }, f, indent=2)
        print("\n[FOTR-v2] FINAL RESULTS\n" + json.dumps(summary, indent=2))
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
    print("[FOTR-v2] device:", device)
    TimeGuardFOTRv2(cfg, device).run(reuse_calibration=bool(args.reuse_calibration))


if __name__ == "__main__":
    main()
