#!/usr/bin/env python3
"""
FIRE: Forecast Innovation--Revision Envelope defense for the TimeGuard/BackTime codebase.

Usage (copy this file + fire_core.py into the TimeGuard repository root):
  python defense_fire.py --defense_config_path configs/fire/PEMS03_backtime_FEDformer_1212/FIRE.yaml

This implementation does NOT use TimeGuard's RCF/NDF or channel-wise pool training.
It trains/loads the poisoned victim model, calibrates a robust innovation->revision envelope
on the (mostly benign) poisoned training sequence, then applies a per-sample backward
forecast-origin sweep and revision clipping at inference time.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import mean_absolute_error, roc_auc_score, average_precision_score
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from forecast_models import TimesNet, FEDformer, SimpleTM
from dataset_attack import load_raw_data
from dataset_defense import TimeDataset
from fire_core import (
    FIRECalibrator,
    FIREConfig,
    build_backward_origin_histories,
    collect_adjacent_transition_arrays,
    defend_origin_sweep,
    diagnostics_to_arrays,
    distribution_summary,
)

MODEL_MAP = {"FEDformer": FEDformer, "TimesNet": TimesNet, "SimpleTM": SimpleTM}


def seed_torch(seed=1):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_config():
    p = argparse.ArgumentParser()
    p.add_argument("--defense_config_path", required=True)
    args = p.parse_args()
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(args.defense_config_path, "r"), Loader=yaml.FullLoader)["FIRE"]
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


def to_2d(raw: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw)
    if raw.ndim == 3:
        return raw[:, :, 0].astype(np.float32)
    return raw.astype(np.float32)


class TimeGuardFIRE:
    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # TimeGuard saves poison modifications in a CSV that contains the full dataset;
        # only the original training split was changed by the attack.
        # EasyDict.copy() returns a plain dict in this environment; wrap the
        # copy so TimeGuard's loader can continue using attribute access.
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
        self.train_set = TimeDataset(self.train_raw, self.mean, self.std, device,
                                     cfg.seq_len, cfg.pred_len, self.train_stamps)
        self.test_set = TimeDataset(self.test_raw, self.mean, self.std, device,
                                    cfg.seq_len, cfg.pred_len, self.test_stamps)

        atk_path = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        if not os.path.exists(atk_path):
            raise FileNotFoundError(atk_path)
        self.attack_dict = torch.load(atk_path, map_location="cpu")

        self.model = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.victim_ckpt = Path(cfg.victim_checkpoint)

    def _forward_tensor(self, x: torch.Tensor, x_mark: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B,L,C] in raw scale
        x = (x - torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)) / torch.as_tensor(
            self.std, device=x.device, dtype=x.dtype
        )
        if x_mark is None:
            x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=x.device, dtype=x.dtype)
        x_des = torch.zeros(x.shape[0], self.cfg.pred_len, x.shape[2], device=x.device, dtype=x.dtype)
        out = self.model(x, x_mark, x_des, None)
        out = out * torch.as_tensor(self.std, device=out.device, dtype=out.dtype) + torch.as_tensor(
            self.mean, device=out.device, dtype=out.dtype
        )
        return out

    def train_or_load_victim(self):
        if self.victim_ckpt.exists() and not bool(self.cfg.force_retrain_victim):
            print(f"[FIRE] Loading victim checkpoint: {self.victim_ckpt}")
            self.model.load_state_dict(torch.load(self.victim_ckpt, map_location=self.device))
            self.model.eval()
            return

        print("[FIRE] Training victim on poisoned training set...")
        loader = DataLoader(self.train_set, batch_size=self.cfg.batch_size, shuffle=True)
        opt = optim.Adam(self.model.parameters(), lr=self.cfg.learning_rate)
        history = []
        for epoch in range(self.cfg.victim_epochs):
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
                enc = enc.float().to(self.device).permute(0, 2, 1)  # B,L,C
                labels = labels.float().to(self.device).permute(0, 2, 1)  # B,H,C raw
                opt.zero_grad()
                out = self._forward_tensor(enc * torch.as_tensor(self.std, device=self.device) + torch.as_tensor(self.mean, device=self.device), x_mark)
                loss = F.smooth_l1_loss(out, labels)
                loss.backward()
                opt.step()
                losses.append(loss.item())
                pbar.set_postfix(loss=f"{loss.item():.4f}")
            rec = {"epoch": epoch + 1, "loss": float(np.mean(losses))}
            history.append(rec)
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print("[FIRE][victim]", rec)

        self.victim_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.victim_ckpt)
        with open(self.output_dir / "victim_training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        self.model.eval()

    @torch.no_grad()
    def predict_dataset(self, dataset: TimeDataset) -> np.ndarray:
        loader = DataLoader(dataset, batch_size=self.cfg.eval_batch_size, shuffle=False)
        preds = []
        self.model.eval()
        for batch in tqdm(loader, desc="Chronological forecast", dynamic_ncols=True):
            if not dataset.use_timestamps:
                enc, _, _, _ = batch
                x_mark = None
            else:
                enc, _, _, x_mark, _, _ = batch
                x_mark = x_mark.float().to(self.device)
            # dataset enc is normalized [B,C,L]
            enc_norm = enc.float().to(self.device).permute(0, 2, 1)
            enc_raw = enc_norm * torch.as_tensor(self.std, device=self.device) + torch.as_tensor(self.mean, device=self.device)
            out = self._forward_tensor(enc_raw, x_mark)
            preds.append(out.cpu().numpy())
        return np.concatenate(preds, axis=0).astype(np.float32)

    def calibrate(self) -> FIRECalibrator:
        print("[FIRE] Calibrating innovation-revision envelope...")
        train_preds = self.predict_dataset(self.train_set)
        innovations, revisions = collect_adjacent_transition_arrays(
            self.train_raw_2d, train_preds, self.cfg.seq_len
        )
        fire_cfg = FIREConfig(
            channel_quantile=float(self.cfg.channel_quantile),
            local_neighbors=int(self.cfg.local_neighbors),
            calibration_fpr=float(self.cfg.calibration_fpr),
            gate_floor=float(self.cfg.gate_floor),
            gate_power=float(self.cfg.gate_power),
            threshold_override=(None if self.cfg.threshold_z is None else float(self.cfg.threshold_z)),
            calibration_z_sample_cap=int(self.cfg.calibration_z_sample_cap),
            seed=int(self.cfg.seed),
        )
        cal = FIRECalibrator(fire_cfg)
        summary = cal.fit(innovations, revisions)
        print("[FIRE][calibration]", json.dumps(summary, indent=2))
        cal.save(self.output_dir)
        with open(self.output_dir / "calibration_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return cal

    @torch.no_grad()
    def forecast_histories_batch(self, histories: np.ndarray) -> np.ndarray:
        # histories [B,L,C], PEMS03 path currently uses no timestamp marks.
        x = torch.from_numpy(histories).float().to(self.device)
        outs = []
        bs = int(self.cfg.eval_batch_size)
        self.model.eval()
        for s in range(0, len(x), bs):
            out = self._forward_tensor(x[s:s+bs])
            outs.append(out.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def _evaluate_histories(self, current_histories: np.ndarray, indices: np.ndarray, clean_targets: np.ndarray,
                            calibrator: FIRECalibrator, tag: str):
        K = int(self.cfg.sweep_depth)
        L = int(self.cfg.seq_len)
        H = int(self.cfg.pred_len)
        usable = indices >= K
        current_histories = current_histories[usable]
        indices = indices[usable]
        clean_targets = clean_targets[usable]

        raw_final, defended_final = [], []
        all_diags: List[List[Dict[str, object]]] = []
        sample_bs = int(self.cfg.sweep_batch_size)

        for s in tqdm(range(0, len(indices), sample_bs), desc=f"FIRE sweep [{tag}]", dynamic_ncols=True):
            e = min(len(indices), s + sample_bs)
            flat_histories = []
            per_sample_histories = []
            for hcur, idx in zip(current_histories[s:e], indices[s:e]):
                hs, _ = build_backward_origin_histories(hcur, self.test_raw_2d, int(idx), K)
                # idx>=K ensures fixed depth K+1
                per_sample_histories.append(hs)
                flat_histories.extend(hs)
            flat = np.stack(flat_histories, axis=0)
            pred_flat = self.forecast_histories_batch(flat)
            pred_flat = pred_flat.reshape(e-s, K+1, H, -1)
            for b in range(e-s):
                raw_preds = [pred_flat[b, j] for j in range(K+1)]
                defended, diags = defend_origin_sweep(raw_preds, per_sample_histories[b], calibrator)
                raw_final.append(raw_preds[-1])
                defended_final.append(defended)
                all_diags.append(diags)

        raw_final = np.asarray(raw_final, np.float32)
        defended_final = np.asarray(defended_final, np.float32)
        diag_arrays = diagnostics_to_arrays(all_diags)
        np.savez_compressed(self.output_dir / f"fire_diagnostics_{tag}.npz", indices=indices,
                            raw_forecast=raw_final, defended_forecast=defended_final,
                            clean_targets=clean_targets, **diag_arrays)
        return raw_final, defended_final, clean_targets, indices, diag_arrays

    def run(self):
        self.train_or_load_victim()
        cal = self.calibrate()

        # Official attacked windows saved by TimeGuard. Stored features are raw-scale [N,C,1,L].
        feat = self.attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist = np.transpose(feat, (0, 2, 1)).astype(np.float32)  # N,L,C
        indices = self.attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        clean_targets = self.attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:  # N,C,H -> N,H,C
            clean_targets = np.transpose(clean_targets, (0, 2, 1)).astype(np.float32)
        attack_targets = self.attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0, 2, 1)).astype(np.float32)

        raw_a, def_a, clean_t_a, idx_a, diag_a = self._evaluate_histories(
            attacked_hist, indices, clean_targets, cal, "attack"
        )

        # Clean histories at exactly the same sample indices for a matched clean-performance comparison.
        clean_hist = np.stack([self.test_raw_2d[i:i+self.cfg.seq_len] for i in indices], axis=0).astype(np.float32)
        clean_future = np.stack([
            self.test_raw_2d[i+self.cfg.seq_len:i+self.cfg.seq_len+self.cfg.pred_len] for i in indices
        ], axis=0).astype(np.float32)
        raw_c, def_c, clean_t_c, idx_c, diag_c = self._evaluate_histories(
            clean_hist, indices, clean_future, cal, "clean"
        )

        # Align attack targets with the K-sample truncation used by _evaluate_histories.
        usable = indices >= int(self.cfg.sweep_depth)
        attack_targets_u = attack_targets[usable]
        atk_vars = self.attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = int(self.attack_dict["pattern_len"].item())

        raw_clean_mae = float(mean_absolute_error(clean_t_c.reshape(-1), raw_c.reshape(-1)))
        def_clean_mae = float(mean_absolute_error(clean_t_c.reshape(-1), def_c.reshape(-1)))
        raw_atk_mae = float(mean_absolute_error(
            attack_targets_u[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            raw_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1)
        ))
        def_atk_mae = float(mean_absolute_error(
            attack_targets_u[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            def_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1)
        ))

        summary = {
            "raw_clean_mae": raw_clean_mae,
            "defended_clean_mae": def_clean_mae,
            "raw_attack_mae": raw_atk_mae,
            "defended_attack_mae": def_atk_mae,
            "attack_mae_gain": def_atk_mae - raw_atk_mae,
            "clean_mae_delta": def_clean_mae - raw_clean_mae,
            "threshold_z": float(cal.threshold_z),
            "sweep_depth": int(self.cfg.sweep_depth),
            "clean_score": distribution_summary(diag_c["max_excess_z"], ""),
            "attack_score": distribution_summary(diag_a["max_excess_z"], ""),
            "clean_min_gate": distribution_summary(diag_c["min_gate"], ""),
            "attack_min_gate": distribution_summary(diag_a["min_gate"], ""),
            "clean_gate_rate": float(np.mean(diag_c["min_gate"] < 0.999999)),
            "attack_gate_rate": float(np.mean(diag_a["min_gate"] < 0.999999)),
        }
        # Oracle diagnostic only: attacked-vs-clean sample discrimination by max excess-z.
        try:
            y = np.concatenate([np.zeros(len(diag_c["max_excess_z"])), np.ones(len(diag_a["max_excess_z"]))])
            sc = np.concatenate([diag_c["max_excess_z"], diag_a["max_excess_z"]])
            summary["oracle_attack_vs_clean_auroc"] = float(roc_auc_score(y, sc))
            summary["oracle_attack_vs_clean_auprc"] = float(average_precision_score(y, sc))
        except Exception as exc:
            summary["oracle_metric_error"] = repr(exc)

        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n[FIRE] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary


def main():
    cfg = parse_config()
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[FIRE] device:", device)
    TimeGuardFIRE(cfg, device).run()


if __name__ == "__main__":
    main()
