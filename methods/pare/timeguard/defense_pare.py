#!/usr/bin/env python3
"""PARE: Persistent Anomalous Revision Erasure for TimeGuard / BackTime.

This is a post-training model repair method. It requires the already-trained poisoned
victim checkpoint and the untrusted training chronology, but it never uses training
future labels, attack labels, attacked variables, trigger length, or target pattern for
calibration or repair.

Copy into the TimeGuard repository root together with pare_core.py and
fire_channel_diag.py, then run with configs/pare/.../PARE.yaml.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import mean_absolute_error, roc_auc_score, average_precision_score
from tqdm import tqdm

from defense_fire import TimeGuardFIRE, MODEL_MAP, seed_torch
from fire_channel_diag import ChannelFIRECalibrator, ChannelFIREConfig
from fire_core import collect_adjacent_transition_arrays, build_backward_origin_histories
from pare_core import (
    EPS,
    PAREConfig,
    build_repair_weights,
    distribution_summary,
    local_thresholds,
    pare_losses,
    persistent_channel_risk,
    robust_scale,
    save_core_summary,
    student_revision_z,
)

BASE_COMMIT = "6e75072882324b034da4af77ddc9b82d97795422"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--defense_config_path", required=True)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--reuse_repaired", action="store_true")
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["PARE"]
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


class PARERunner:
    def __init__(self, cfg, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(cfg.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # TimeGuardFIRE is reused only for dataset/model/checkpoint compatibility.
        self.base = TimeGuardFIRE(cfg, device)
        self.teacher = self.base.model
        self.student = None
        self.channel_cal = None

        self.train_preds = None
        self.train_z = None
        self.expected_median = None
        self.expected_scale = None
        self.local_threshold = None
        self.persistent_risk = None
        self.repair_weight = None
        self.data_scale = None

        self.repaired_ckpt = Path(cfg.repaired_checkpoint)

    def ensure_victim(self):
        self.base.train_or_load_victim()
        self.teacher = self.base.model
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad_(False)

    def _student_forward(self, x_raw: torch.Tensor) -> torch.Tensor:
        mean = torch.as_tensor(self.base.mean, device=x_raw.device, dtype=x_raw.dtype)
        std = torch.as_tensor(self.base.std, device=x_raw.device, dtype=x_raw.dtype)
        x = (x_raw - mean) / std
        x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=x.device, dtype=x.dtype)
        x_des = torch.zeros(x.shape[0], int(self.cfg.pred_len), x.shape[2], device=x.device, dtype=x.dtype)
        out = self.student(x, x_mark, x_des, None)
        return out * std + mean

    def build_probe_bank(self):
        print("[PARE] Building frozen-victim forecast-origin probe bank...")
        self.train_preds = self.base.predict_dataset(self.base.train_set)
        innov, rev = collect_adjacent_transition_arrays(
            self.base.train_raw_2d, self.train_preds, int(self.cfg.seq_len)
        )
        ccfg = ChannelFIREConfig(
            n_bins=int(self.cfg.channel_bins),
            min_bin_count=int(self.cfg.min_bin_count),
            calibration_fpr=float(self.cfg.channel_calibration_fpr),
            scale_floor_ratio=float(self.cfg.scale_floor_ratio),
        )
        cal = ChannelFIRECalibrator(ccfg)
        cal_summary = cal.fit(innov, rev)
        d = cal.score_arrays(innov, rev)
        z = d["excess_z"].astype(np.float32)

        core_cfg = PAREConfig(
            sweep_depth=int(self.cfg.sweep_depth),
            persistence_tail_fraction=float(self.cfg.persistence_tail_fraction),
            repair_fpr=float(self.cfg.repair_fpr),
            lambda_keep=float(self.cfg.lambda_keep),
        )
        risk = persistent_channel_risk(
            z,
            sweep_depth=core_cfg.sweep_depth,
            tail_fraction=core_cfg.persistence_tail_fraction,
        )
        thr = local_thresholds(z, core_cfg.repair_fpr)
        w = build_repair_weights(z, risk["persistent_risk"], thr)

        self.channel_cal = cal
        self.train_z = z
        self.expected_median = d["expected_revision_median"].astype(np.float32)
        self.expected_scale = d["expected_revision_scale"].astype(np.float32)
        self.local_threshold = thr
        self.persistent_risk = risk["persistent_risk"].astype(np.float32)
        self.repair_weight = w["repair_weight"].astype(np.float32)
        self.data_scale = robust_scale(self.base.train_raw_2d, axis=0, floor_ratio=1e-3)

        cal.save(self.output_dir)
        with open(self.output_dir / "channel_calibration_summary.json", "w") as f:
            json.dump(cal_summary, f, indent=2)
        np.savez_compressed(
            self.output_dir / "pare_probe_summary.npz",
            persistence_score=risk["persistence_score"],
            persistence_robust_z=risk["persistence_robust_z"],
            persistent_risk=self.persistent_risk,
            local_threshold=self.local_threshold,
            repair_weight_mean=np.mean(self.repair_weight, axis=0).astype(np.float32),
            repair_weight_max=np.max(self.repair_weight, axis=0).astype(np.float32),
            data_scale=self.data_scale,
        )
        save_core_summary(
            self.output_dir / "pare_probe_summary.json",
            core_cfg,
            {
                "persistence_score": risk["persistence_score"],
                "persistent_risk": self.persistent_risk,
                "local_threshold": self.local_threshold,
                "repair_weight": self.repair_weight,
            },
        )
        print("[PARE][probe]", json.dumps({
            "n_transitions": int(len(z)),
            "num_channels": int(z.shape[1]),
            "persistence_score": distribution_summary(risk["persistence_score"]),
            "persistent_risk": distribution_summary(self.persistent_risk),
            "repair_weight": distribution_summary(self.repair_weight),
            "repair_active_rate": float(np.mean(self.repair_weight > 0)),
        }, indent=2))

    def _make_split(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(int(self.cfg.seed))
        order = rng.permutation(n)
        nv = max(1, int(round(n * float(self.cfg.repair_val_fraction))))
        val = np.sort(order[:nv])
        train = np.sort(order[nv:])
        return train.astype(np.int64), val.astype(np.int64)

    def _batch_arrays(self, bank_idx: np.ndarray):
        # bank index 0 corresponds to current chronological window start 1.
        starts = bank_idx + 1
        L = int(self.cfg.seq_len)
        histories = np.stack([
            self.base.train_raw_2d[int(s):int(s) + L] for s in starts
        ], axis=0).astype(np.float32)
        teacher_prev = self.train_preds[bank_idx].astype(np.float32)
        teacher_cur = self.train_preds[bank_idx + 1].astype(np.float32)
        med = self.expected_median[bank_idx]
        scale = self.expected_scale[bank_idx]
        weight = self.repair_weight[bank_idx]
        return histories, teacher_prev, teacher_cur, med, scale, weight

    def _run_bank_indices(self, indices: np.ndarray, train: bool, optimizer=None) -> Dict[str, float]:
        bs = int(self.cfg.repair_batch_size)
        rows = []
        if train:
            self.student.train()
        else:
            self.student.eval()

        rev_scale = torch.as_tensor(self.channel_cal.revision_scale, device=self.device, dtype=torch.float32)
        local_thr = torch.as_tensor(self.local_threshold, device=self.device, dtype=torch.float32)
        data_scale = torch.as_tensor(self.data_scale, device=self.device, dtype=torch.float32)

        iterator = range(0, len(indices), bs)
        if train:
            iterator = tqdm(iterator, desc="PARE repair", dynamic_ncols=True, leave=False)

        for s in iterator:
            idx = indices[s:s + bs]
            h, prev, cur, med, scale, weight = self._batch_arrays(idx)
            h_t = torch.as_tensor(h, device=self.device)
            prev_t = torch.as_tensor(prev, device=self.device)
            cur_t = torch.as_tensor(cur, device=self.device)
            med_t = torch.as_tensor(med, device=self.device)
            scale_t = torch.as_tensor(scale, device=self.device)
            w_t = torch.as_tensor(weight, device=self.device)

            if train:
                optimizer.zero_grad(set_to_none=True)
                pred = self._student_forward(h_t)
                out = pare_losses(
                    pred, cur_t, prev_t, rev_scale, med_t, scale_t,
                    local_thr, w_t, data_scale, float(self.cfg.lambda_keep),
                )
                out["loss"].backward()
                torch.nn.utils.clip_grad_norm_(self.student.parameters(), float(self.cfg.grad_clip))
                optimizer.step()
            else:
                with torch.no_grad():
                    pred = self._student_forward(h_t)
                    out = pare_losses(
                        pred, cur_t, prev_t, rev_scale, med_t, scale_t,
                        local_thr, w_t, data_scale, float(self.cfg.lambda_keep),
                    )

            rows.append([
                float(out["loss"].detach().cpu()),
                float(out["erase_loss"].detach().cpu()),
                float(out["keep_loss"].detach().cpu()),
                float(out["violation"].detach().mean().cpu()),
                float((out["violation"].detach() > 0).float().mean().cpu()),
            ])

        a = np.asarray(rows, dtype=np.float64)
        return {
            "loss": float(a[:, 0].mean()),
            "erase_loss": float(a[:, 1].mean()),
            "keep_loss": float(a[:, 2].mean()),
            "mean_violation": float(a[:, 3].mean()),
            "violation_rate": float(a[:, 4].mean()),
        }

    def repair(self):
        if self.train_preds is None:
            raise RuntimeError("build_probe_bank first")
        self.student = copy.deepcopy(self.teacher).to(self.device)
        self.student.train()
        for p in self.student.parameters():
            p.requires_grad_(True)

        train_idx, val_idx = self._make_split(len(self.train_z))
        opt = torch.optim.Adam(self.student.parameters(), lr=float(self.cfg.repair_learning_rate))
        best = float("inf")
        bad = 0
        history = []

        print(f"[PARE] Repairing model with {len(train_idx)} transitions; validation={len(val_idx)}")
        for epoch in range(int(self.cfg.repair_epochs)):
            rng = np.random.default_rng(int(self.cfg.seed) + epoch)
            train_order = rng.permutation(train_idx)
            tr = self._run_bank_indices(train_order, train=True, optimizer=opt)
            va = self._run_bank_indices(val_idx, train=False)
            rec = {"epoch": epoch + 1, "train": tr, "val": va}
            history.append(rec)
            print("[PARE][repair]", json.dumps(rec, indent=2))

            if va["loss"] < best - 1e-6:
                best = va["loss"]
                bad = 0
                self.repaired_ckpt.parent.mkdir(parents=True, exist_ok=True)
                torch.save(self.student.state_dict(), self.repaired_ckpt)
            else:
                bad += 1
                if bad >= int(self.cfg.repair_patience):
                    print(f"[PARE] Early stop at epoch {epoch + 1}")
                    break

        with open(self.output_dir / "repair_training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        self.student.load_state_dict(torch.load(self.repaired_ckpt, map_location=self.device))
        self.student.eval()

    def load_repaired(self):
        if not self.repaired_ckpt.exists():
            raise FileNotFoundError(self.repaired_ckpt)
        self.student = copy.deepcopy(self.teacher).to(self.device)
        self.student.load_state_dict(torch.load(self.repaired_ckpt, map_location=self.device))
        self.student.eval()

    @torch.no_grad()
    def _predict_histories(self, histories: np.ndarray, model: str) -> np.ndarray:
        bs = int(self.cfg.eval_batch_size)
        out = []
        for s in range(0, len(histories), bs):
            x = torch.as_tensor(histories[s:s + bs], device=self.device, dtype=torch.float32)
            if model == "teacher":
                y = self.base._forward_tensor(x)
            else:
                y = self._student_forward(x)
            out.append(y.cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    @torch.no_grad()
    def _revision_diagnostic(self, histories: np.ndarray, indices: np.ndarray, tag: str):
        """Diagnostic only: compare max-over-origin channel z before/after repair."""
        K = int(self.cfg.sweep_depth)
        usable = indices >= K
        histories = histories[usable]
        indices = indices[usable]
        H = int(self.cfg.pred_len)
        C = histories.shape[-1]
        all_tz, all_sz = [], []
        bs = 64
        for s in tqdm(range(0, len(indices), bs), desc=f"PARE diag [{tag}]", dynamic_ncols=True):
            e = min(len(indices), s + bs)
            sweeps = []
            for hcur, idx in zip(histories[s:e], indices[s:e]):
                hs, _ = build_backward_origin_histories(hcur, self.base.test_raw_2d, int(idx), K)
                sweeps.append(np.stack(hs, axis=0))
            sweeps = np.stack(sweeps, axis=0).astype(np.float32)
            flat = sweeps.reshape(-1, sweeps.shape[2], C)
            tp = self._predict_histories(flat, "teacher").reshape(e-s, K+1, H, C)
            sp = self._predict_histories(flat, "student").reshape(e-s, K+1, H, C)
            innov = sweeps[:, 1:, -1, :] - tp[:, :-1, 0, :]
            trev = tp[:, 1:, :-1, :] - tp[:, :-1, 1:, :]
            srev = sp[:, 1:, :-1, :] - tp[:, :-1, 1:, :]
            d_t = self.channel_cal.score_arrays(innov.reshape(-1,C), trev.reshape(-1,H-1,C))
            med = d_t["expected_revision_median"].reshape(e-s,K,C)
            scale = d_t["expected_revision_scale"].reshape(e-s,K,C)
            rscale = self.channel_cal.revision_scale[None,None,:,:]
            sr = np.sqrt(np.mean(np.square(srev / (rscale + EPS)), axis=2) + EPS)
            sz = (sr - med) / (scale + EPS)
            tz = d_t["excess_z"].reshape(e-s,K,C)
            all_tz.append(np.max(tz, axis=1))
            all_sz.append(np.max(sz, axis=1))
        ret = {
            "indices": indices,
            "teacher_max_z": np.concatenate(all_tz, axis=0).astype(np.float32),
            "repaired_max_z": np.concatenate(all_sz, axis=0).astype(np.float32),
        }
        np.savez_compressed(self.output_dir / f"pare_revision_diagnostic_{tag}.npz", **ret)
        return ret, usable

    def evaluate(self):
        attack_dict = self.base.attack_dict
        feat = attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist_all = np.transpose(feat, (0, 2, 1)).astype(np.float32)
        indices_all = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        usable = indices_all >= int(self.cfg.sweep_depth)
        attacked_hist = attacked_hist_all[usable]
        indices = indices_all[usable]
        clean_hist = np.stack([
            self.base.test_raw_2d[i:i + int(self.cfg.seq_len)] for i in indices
        ], axis=0).astype(np.float32)

        teacher_a = self._predict_histories(attacked_hist, "teacher")
        repaired_a = self._predict_histories(attacked_hist, "student")
        teacher_c = self._predict_histories(clean_hist, "teacher")
        repaired_c = self._predict_histories(clean_hist, "student")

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
        non_mask = np.ones(teacher_a.shape[-1], dtype=bool)
        non_mask[atk_vars] = False

        raw_clean = float(mean_absolute_error(clean_targets.reshape(-1), teacher_c.reshape(-1)))
        rep_clean = float(mean_absolute_error(clean_targets.reshape(-1), repaired_c.reshape(-1)))
        raw_attack = float(mean_absolute_error(
            attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            teacher_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
        ))
        rep_attack = float(mean_absolute_error(
            attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            repaired_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
        ))
        raw_non = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1), teacher_a[:, :, non_mask].reshape(-1)
        ))
        rep_non = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1), repaired_a[:, :, non_mask].reshape(-1)
        ))

        # Optional but highly useful mechanism diagnostic.
        diag_a, _ = self._revision_diagnostic(attacked_hist_all, indices_all, "attack")
        full_clean_hist = np.stack([
            self.base.test_raw_2d[i:i + int(self.cfg.seq_len)] for i in indices_all
        ], axis=0).astype(np.float32)
        diag_c, _ = self._revision_diagnostic(full_clean_hist, indices_all, "clean")

        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "raw_clean_mae": raw_clean,
            "repaired_clean_mae": rep_clean,
            "clean_mae_delta": rep_clean - raw_clean,
            "raw_attack_mae": raw_attack,
            "repaired_attack_mae": rep_attack,
            "attack_mae_gain": rep_attack - raw_attack,
            "raw_nonattacked_mae_on_triggered_inputs": raw_non,
            "repaired_nonattacked_mae_on_triggered_inputs": rep_non,
            "nonattacked_mae_delta": rep_non - raw_non,
            "persistent_risk": distribution_summary(self.persistent_risk),
            "train_repair_weight": distribution_summary(self.repair_weight),
            "attack_teacher_max_z": distribution_summary(diag_a["teacher_max_z"]),
            "attack_repaired_max_z": distribution_summary(diag_a["repaired_max_z"]),
            "clean_teacher_max_z": distribution_summary(diag_c["teacher_max_z"]),
            "clean_repaired_max_z": distribution_summary(diag_c["repaired_max_z"]),
        }
        try:
            y = np.zeros(len(self.persistent_risk), dtype=np.int64)
            y[atk_vars] = 1
            summary["oracle_attacked_channel_risk_auroc"] = float(roc_auc_score(y, self.persistent_risk))
            summary["oracle_attacked_channel_risk_auprc"] = float(average_precision_score(y, self.persistent_risk))
        except Exception as exc:
            summary["oracle_channel_metric_error"] = repr(exc)

        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n[PARE] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary

    def run(self, reuse_repaired: bool = False):
        self.ensure_victim()
        self.build_probe_bank()
        if reuse_repaired:
            self.load_repaired()
        else:
            self.repair()
        return self.evaluate()


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
        cfg.repaired_checkpoint = str(Path(args.output_dir) / "pare_repaired.pth")
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[PARE] device:", device)
    PARERunner(cfg, device).run(reuse_repaired=bool(args.reuse_repaired))


if __name__ == "__main__":
    main()
