#!/usr/bin/env python3
"""
FIRE evaluation adapter for the official TDBA repository.

Copy eval_fire_tdba.py and fire_core.py into TDBA/TDBA/ (same directory as trainer.py),
then run after the official attacker and victim checkpoints have been generated.

The defense does not use delta_t, attacked variables, trigger length, or target position.
Those quantities are read only AFTER prediction for oracle evaluation metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import mean_absolute_error, roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import load_raw_data
from trainer import Trainer, MODEL_MAP
from fire_core import (
    FIRECalibrator, FIREConfig, build_backward_origin_histories,
    collect_adjacent_transition_arrays, defend_origin_sweep,
    diagnostics_to_arrays, distribution_summary,
)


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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attacker_ckpt", required=True)
    p.add_argument("--victim_ckpt", required=True)
    p.add_argument("--output_dir", default="./outputs/fire_tdba")
    p.add_argument("--model_name", default="Autoformer")
    p.add_argument("--dataset", default="PEMS03")
    p.add_argument("--pattern_type", default="cone")
    p.add_argument("--trigger_name", default="TgrGCN")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--sweep_depth", type=int, default=6)
    p.add_argument("--eval_batch_size", type=int, default=256)
    p.add_argument("--sweep_batch_size", type=int, default=64)
    p.add_argument("--channel_quantile", type=float, default=0.90)
    p.add_argument("--local_neighbors", type=int, default=512)
    p.add_argument("--calibration_fpr", type=float, default=0.01)
    p.add_argument("--threshold_z", type=float, default=None)
    p.add_argument("--gate_floor", type=float, default=0.0)
    p.add_argument("--gate_power", type=float, default=1.0)
    p.add_argument("--train_victim_if_missing", action="store_true")
    return p.parse_args()


def build_config(args):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open("configs/train_config.yaml", "r"), Loader=yaml.FullLoader)["Train"]
    cfg["model_name"] = args.model_name
    cfg["dataset"] = args.dataset
    cfg["pattern_type"] = args.pattern_type
    cfg["trigger_name"] = args.trigger_name
    cfg["Dataset"] = default["Dataset"][args.dataset]
    cfg["Target_Pattern"] = default["Target_Pattern"][args.pattern_type]
    cfg["Model"] = default["Model"][args.model_name]
    cfg["Model"]["c_out"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["enc_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Model"]["dec_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Surrogate"] = default["Model"][cfg["surrogate_name"]]
    cfg["Surrogate"]["c_out"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Surrogate"]["enc_in"] = cfg["Dataset"]["num_of_vertices"]
    cfg["Surrogate"]["dec_in"] = cfg["Dataset"]["num_of_vertices"]
    return edict(cfg)


def to_2d(raw):
    raw = np.asarray(raw)
    return raw[:, :, 0].astype(np.float32) if raw.ndim == 3 else raw.astype(np.float32)


class TDBAFIRE:
    def __init__(self, args, cfg, device):
        self.args, self.cfg, self.device = args, cfg, device
        self.outdir = Path(args.output_dir)
        self.outdir.mkdir(parents=True, exist_ok=True)

        if not cfg.Dataset.use_timestamps:
            (train_mean, train_std, train_raw, test_raw, val_raw) = load_raw_data(cfg.Dataset)
            train_stamps = test_stamps = val_stamps = None
        else:
            (train_mean, train_std, train_raw, test_raw, val_raw,
             train_stamps, test_stamps, val_stamps) = load_raw_data(cfg.Dataset)
        self.train_mean, self.train_std = train_mean, train_std
        self.train_raw, self.test_raw, self.val_raw = train_raw, test_raw, val_raw
        self.test_raw_2d = to_2d(test_raw)

        # Reproduce official constructor shapes; attacker checkpoint replaces its learned state.
        scaler = StandardScaler()
        if not cfg.Dataset.use_timestamps:
            scaler.fit(train_raw[:, :, 0])
        else:
            scaler.fit(train_raw)
        spatial_poison_num = max(int(round(train_raw.shape[1] * cfg.alpha_s)), 1)
        atk_vars_np = np.random.choice(np.arange(train_raw.shape[1]), size=spatial_poison_num, replace=False)
        atk_vars = torch.from_numpy(atk_vars_np).long().to(device)
        target_pattern = torch.tensor(cfg.Target_Pattern).float().to(device)
        std = torch.tensor(scaler.var_ ** 0.5).float().to(device)
        mean = torch.tensor(scaler.mean_).float().to(device)
        atk_vars_std, atk_vars_mean = std[atk_vars], mean[atk_vars]
        result = torch.zeros(atk_vars.shape[0], target_pattern.shape[0], device=device)
        for j, v in enumerate(atk_vars):
            result[j] = target_pattern * std[v]
        target_pattern = result

        self.trainer = Trainer(
            cfg, atk_vars, target_pattern, train_mean, train_std, atk_vars_std, atk_vars_mean,
            train_raw, test_raw, val_raw, train_stamps, test_stamps, val_stamps, device,
            num_for_hist=cfg.Model.seq_len, num_for_futr=cfg.Model.pred_len,
            trigger_name=args.trigger_name,
        )
        state = torch.load(args.attacker_ckpt, map_location=device)
        self.trainer.load_attacker(state)

        victim_path = Path(args.victim_ckpt)
        if not victim_path.exists():
            if not args.train_victim_if_missing:
                raise FileNotFoundError(f"Victim checkpoint not found: {victim_path}")
            print("[FIRE-TDBA] victim missing; running official Trainer.test()...")
            victim_path.parent.mkdir(parents=True, exist_ok=True)
            self.trainer.test(fc_model_path=str(victim_path))
        self.model = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.model.load_state_dict(torch.load(victim_path, map_location=device))
        self.model.eval()

        # Materialize the poisoned training series exactly as the official attack does.
        self.trainer.attacker.sparse_inject_batch()
        poisoned = self.trainer.attacker.dataset.poisoned_data.detach().cpu().numpy()  # C,1,T
        self.poisoned_train_2d = poisoned[:, 0, :].T.astype(np.float32)

    @torch.no_grad()
    def forward_histories(self, histories: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(histories).float().to(self.device)
        mean = torch.as_tensor(self.train_mean, dtype=x.dtype, device=x.device)
        std = torch.as_tensor(self.train_std, dtype=x.dtype, device=x.device)
        x = (x - mean) / std
        outs = []
        for s in range(0, len(x), self.args.eval_batch_size):
            xb = x[s:s+self.args.eval_batch_size]
            x_mark = torch.zeros(xb.shape[0], xb.shape[1], 4, device=xb.device, dtype=xb.dtype)
            x_des = torch.zeros(xb.shape[0], self.cfg.Model.pred_len, xb.shape[2], device=xb.device, dtype=xb.dtype)
            y = self.model(xb, x_mark, x_des, None)
            y = y * std + mean
            outs.append(y.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def chronological_predictions(self, raw_2d: np.ndarray) -> np.ndarray:
        L, H = int(self.cfg.Model.seq_len), int(self.cfg.Model.pred_len)
        n = len(raw_2d) - L - H + 1
        preds = []
        bs = self.args.eval_batch_size
        for s in tqdm(range(0, n, bs), desc="TDBA calibration forecast", dynamic_ncols=True):
            hist = np.stack([raw_2d[i:i+L] for i in range(s, min(n, s+bs))], axis=0)
            preds.append(self.forward_histories(hist))
        return np.concatenate(preds, axis=0)

    def calibrate(self):
        pred = self.chronological_predictions(self.poisoned_train_2d)
        innovations, revisions = collect_adjacent_transition_arrays(
            self.poisoned_train_2d, pred, int(self.cfg.Model.seq_len)
        )
        fire_cfg = FIREConfig(
            channel_quantile=self.args.channel_quantile,
            local_neighbors=self.args.local_neighbors,
            calibration_fpr=self.args.calibration_fpr,
            gate_floor=self.args.gate_floor,
            gate_power=self.args.gate_power,
            threshold_override=self.args.threshold_z,
            seed=self.args.seed,
        )
        cal = FIRECalibrator(fire_cfg)
        summary = cal.fit(innovations, revisions)
        cal.save(self.outdir)
        with open(self.outdir / "calibration_summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("[FIRE-TDBA][calibration]", json.dumps(summary, indent=2))
        return cal

    def gather_official_attack_windows(self):
        histories, targets, clean_targets, indices, deltas = [], [], [], [], []
        loader = self.trainer.atk_test_loader
        for batch in tqdm(loader, desc="Gather official TDBA attacked windows", dynamic_ncols=True):
            if not self.trainer.use_timestamps:
                _, enc, lab, clean_lab, idx, delta = batch
            else:
                _, enc, lab, clean_lab, _, _, idx, delta = batch
            enc = self.trainer.atk_test_set.denormalize(enc).cpu().numpy()  # B,C,1,L
            enc = enc[:, :, 0, :].transpose(0, 2, 1)                      # B,L,C
            lab = lab.cpu().numpy().transpose(0, 2, 1)                    # B,H,C
            clean_lab = clean_lab.cpu().numpy().transpose(0, 2, 1)
            histories.append(enc.astype(np.float32))
            targets.append(lab.astype(np.float32))
            clean_targets.append(clean_lab.astype(np.float32))
            indices.append(np.asarray(idx, dtype=np.int64))
            deltas.extend(delta)
        return (np.concatenate(histories), np.concatenate(targets), np.concatenate(clean_targets),
                np.concatenate(indices), deltas)

    def evaluate_histories(self, current_histories, indices, clean_targets, cal, tag):
        K, L, H = self.args.sweep_depth, int(self.cfg.Model.seq_len), int(self.cfg.Model.pred_len)
        usable = indices >= K
        current_histories, indices, clean_targets = current_histories[usable], indices[usable], clean_targets[usable]
        raw_final, def_final, all_diags = [], [], []
        for s in tqdm(range(0, len(indices), self.args.sweep_batch_size), desc=f"FIRE-TDBA sweep [{tag}]", dynamic_ncols=True):
            e = min(len(indices), s+self.args.sweep_batch_size)
            per_h, flat = [], []
            for cur, idx in zip(current_histories[s:e], indices[s:e]):
                hs, _ = build_backward_origin_histories(cur, self.test_raw_2d, int(idx), K)
                per_h.append(hs); flat.extend(hs)
            pf = self.forward_histories(np.stack(flat)).reshape(e-s, K+1, H, -1)
            for b in range(e-s):
                raws = [pf[b,j] for j in range(K+1)]
                defended, diags = defend_origin_sweep(raws, per_h[b], cal)
                raw_final.append(raws[-1]); def_final.append(defended); all_diags.append(diags)
        raw_final, def_final = np.asarray(raw_final), np.asarray(def_final)
        da = diagnostics_to_arrays(all_diags)
        np.savez_compressed(self.outdir / f"fire_diagnostics_{tag}.npz", indices=indices,
                            raw_forecast=raw_final, defended_forecast=def_final,
                            clean_targets=clean_targets, **da)
        return raw_final, def_final, clean_targets, indices, da, usable

    @staticmethod
    def attacked_region_mae(pred: np.ndarray, target: np.ndarray, atk_vars: np.ndarray,
                            deltas: List[List[int]], pattern_len: int) -> float:
        a, b = [], []
        for i in range(len(pred)):
            for j, v in enumerate(atk_vars):
                dt = int(deltas[i][j])
                end = min(pred.shape[1], dt + pattern_len)
                if dt < end:
                    a.append(pred[i, dt:end, int(v)])
                    b.append(target[i, dt:end, int(v)])
        return float(mean_absolute_error(np.concatenate(b), np.concatenate(a)))

    @staticmethod
    def nonattacked_region_mae(pred, target, atk_vars, deltas, pattern_len):
        mask = np.ones_like(target, dtype=bool)
        for i in range(len(pred)):
            for j, v in enumerate(atk_vars):
                dt = int(deltas[i][j]); end = min(pred.shape[1], dt + pattern_len)
                mask[i, dt:end, int(v)] = False
        return float(mean_absolute_error(target[mask], pred[mask]))

    def run(self):
        cal = self.calibrate()
        atk_hist, atk_target, atk_clean, indices, deltas = self.gather_official_attack_windows()
        raw_a, def_a, _, idx_a, da, usable = self.evaluate_histories(atk_hist, indices, atk_clean, cal, "attack")
        atk_target = atk_target[usable]
        deltas_u = [d for d, u in zip(deltas, usable) if u]

        clean_hist = np.stack([self.test_raw_2d[i:i+self.cfg.Model.seq_len] for i in indices], axis=0)
        clean_future = np.stack([
            self.test_raw_2d[i+self.cfg.Model.seq_len:i+self.cfg.Model.seq_len+self.cfg.Model.pred_len]
            for i in indices
        ], axis=0)
        raw_c, def_c, clean_t, idx_c, dc, _ = self.evaluate_histories(clean_hist, indices, clean_future, cal, "clean")

        atk_vars = self.trainer.attacker.atk_vars.detach().cpu().numpy().astype(np.int64)
        pattern_len = int(self.trainer.attacker.pattern_len)
        summary = {
            "raw_clean_mae": float(mean_absolute_error(clean_t.reshape(-1), raw_c.reshape(-1))),
            "defended_clean_mae": float(mean_absolute_error(clean_t.reshape(-1), def_c.reshape(-1))),
            "raw_attack_mae": self.attacked_region_mae(raw_a, atk_target, atk_vars, deltas_u, pattern_len),
            "defended_attack_mae": self.attacked_region_mae(def_a, atk_target, atk_vars, deltas_u, pattern_len),
            "raw_nonattacked_mae_on_triggered_inputs": self.nonattacked_region_mae(raw_a, atk_target, atk_vars, deltas_u, pattern_len),
            "defended_nonattacked_mae_on_triggered_inputs": self.nonattacked_region_mae(def_a, atk_target, atk_vars, deltas_u, pattern_len),
            "threshold_z": float(cal.threshold_z),
            "sweep_depth": int(self.args.sweep_depth),
            "clean_score": distribution_summary(dc["max_excess_z"]),
            "attack_score": distribution_summary(da["max_excess_z"]),
            "clean_min_gate": distribution_summary(dc["min_gate"]),
            "attack_min_gate": distribution_summary(da["min_gate"]),
            "clean_gate_rate": float(np.mean(dc["min_gate"] < 0.999999)),
            "attack_gate_rate": float(np.mean(da["min_gate"] < 0.999999)),
        }
        summary["attack_mae_gain"] = summary["defended_attack_mae"] - summary["raw_attack_mae"]
        summary["clean_mae_delta"] = summary["defended_clean_mae"] - summary["raw_clean_mae"]
        try:
            y = np.concatenate([np.zeros(len(dc["max_excess_z"])), np.ones(len(da["max_excess_z"]))])
            sc = np.concatenate([dc["max_excess_z"], da["max_excess_z"]])
            summary["oracle_attack_vs_clean_auroc"] = float(roc_auc_score(y, sc))
            summary["oracle_attack_vs_clean_auprc"] = float(average_precision_score(y, sc))
        except Exception as exc:
            summary["oracle_metric_error"] = repr(exc)

        with open(self.outdir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n[FIRE-TDBA] FINAL RESULTS\n" + json.dumps(summary, indent=2))


def main():
    args = parse_args()
    seed_torch(args.seed)
    cfg = build_config(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[FIRE-TDBA] device:", device)
    TDBAFIRE(args, cfg, device).run()


if __name__ == "__main__":
    main()
