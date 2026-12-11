#!/usr/bin/env python3
"""OGSI: Origin-Guided Selective Invariance for TimeGuard / BackTime.

Primary mechanism
-----------------
1. Reuse or reproduce the validated FOTR-v2 training-chronology exposure score.
2. Convert score ratio rho into continuous channel-window reliability
       w = [1-rho]_+^2.
3. Train a fresh forecaster for a short reliability-weighted warm-up.
4. From warm-up predictions, estimate the normal adjacent-origin revision envelope
   using continuous reliability weights.
5. Continue training with one objective:
       w_i * L_supervised + (1-w_i) * w_{i-1} * L_origin_invariance.
   Suspicious labels therefore lose influence, while a suspicious current origin is
   constrained only when its previous origin is a credible behavioral anchor.
6. Evaluate by ordinary one-pass inference. Attack metadata is opened only after
   training is finished.

No target reconstruction, pseudo labels, gradient-ascent unlearning, trigger inversion,
attacked-channel count, target pattern, trigger length, or attack-test metadata is used
for mitigation.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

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

from ogsi_core import (
    ExposureConfig,
    bounded_origin_invariance_loss,
    build_chronological_forecast_stacks,
    calibrate_exposure,
    calibrate_revision_envelope,
    distribution_summary,
    fotr_v2_scores_numpy,
    ogsi_mix_loss,
    score_ratio_to_reliability,
)
from ogsi_dataset import AdjacentOriginPairDataset
from timeguard_metrics import timeguard_fder

MODEL_MAP = {"FEDformer": FEDformer, "TimesNet": TimesNet, "SimpleTM": SimpleTM}
BASE_COMMIT = "2e1f39e6467aa4b73a358ecce8effb8995e1a7cd"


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
    p.add_argument("--reuse_exposure", action="store_true")
    p.add_argument("--reuse_revision_envelope", action="store_true")
    p.add_argument("--reuse_trained", action="store_true")
    p.add_argument(
        "--filter_only",
        action="store_true",
        help="Ablation: use reliability-weighted supervision throughout; disable OGSI invariance.",
    )
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["OGSI"]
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


class TimeGuardOGSI:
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
        self.pair_set = AdjacentOriginPairDataset(self.train_set)

        self.attack_path = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        if not os.path.exists(self.attack_path):
            raise FileNotFoundError(self.attack_path)

        self.victim_ckpt = Path(cfg.victim_checkpoint)
        self.exposure_path = self.output_dir / "ogsi_training_exposure.npz"
        self.exposure_summary_path = self.output_dir / "ogsi_exposure_summary.json"
        self.revision_path = self.output_dir / "ogsi_revision_envelope.npz"
        self.revision_summary_path = self.output_dir / "ogsi_revision_summary.json"
        self.final_ckpt = self.output_dir / "ogsi_final.pth"

        self.victim = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.model: Optional[torch.nn.Module] = None
        self.score_ratio: Optional[np.ndarray] = None
        self.reliability: Optional[np.ndarray] = None
        self.rev_center: Optional[np.ndarray] = None
        self.rev_radius: Optional[np.ndarray] = None
        self.exposure_summary: Dict[str, object] = {}
        self.revision_summary: Dict[str, object] = {}

    @property
    def origin_depth(self) -> int:
        return min(int(self.cfg.seq_len) - 1, int(self.cfg.pred_len) // 2)

    def _forward(self, model, x_raw: torch.Tensor, x_mark: Optional[torch.Tensor] = None):
        mean = torch.as_tensor(self.mean, device=x_raw.device, dtype=x_raw.dtype)
        std = torch.as_tensor(self.std, device=x_raw.device, dtype=x_raw.dtype)
        x = (x_raw - mean) / std
        if x_mark is None:
            x_mark = torch.zeros(x.shape[0], x.shape[1], 4, device=x.device, dtype=x.dtype)
        x_des = torch.zeros(
            x.shape[0], int(self.cfg.pred_len), x.shape[2],
            device=x.device, dtype=x.dtype,
        )
        y = model(x, x_mark, x_des, None)
        return y * std + mean

    def ensure_victim(self) -> None:
        if self.victim_ckpt.exists() and not bool(self.cfg.force_retrain_victim):
            print(f"[OGSI] Loading frozen poisoned victim for exposure only: {self.victim_ckpt}")
            self.victim.load_state_dict(torch.load(self.victim_ckpt, map_location=self.device))
            self.victim.eval()
            return

        print("[OGSI] Victim checkpoint missing; training the ordinary poisoned victim.")
        loader = DataLoader(
            self.train_set, batch_size=int(self.cfg.batch_size), shuffle=True, num_workers=0
        )
        opt = optim.Adam(self.victim.parameters(), lr=float(self.cfg.learning_rate))
        for epoch in range(1, int(self.cfg.victim_epochs) + 1):
            self.victim.train()
            losses = []
            for batch in tqdm(loader, desc=f"Victim {epoch}/{self.cfg.victim_epochs}", dynamic_ncols=True):
                enc_raw, labels, x_mark, _ = self._unpack_single(batch)
                opt.zero_grad(set_to_none=True)
                pred = self._forward(self.victim, enc_raw, x_mark)
                loss = F.smooth_l1_loss(pred, labels)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach().cpu()))
            print(f"[OGSI][victim] epoch={epoch} loss={np.mean(losses):.6f}")
        self.victim_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.victim.state_dict(), self.victim_ckpt)
        self.victim.eval()

    def _unpack_single(self, batch):
        if not self.train_set.use_timestamps:
            enc, labels, _, idx = batch
            x_mark = None
        else:
            enc, labels, _, x_mark, _, idx = batch
            x_mark = x_mark.float().to(self.device)
        enc_norm = enc.float().to(self.device).permute(0, 2, 1)
        labels = labels.float().to(self.device).permute(0, 2, 1)
        mean = torch.as_tensor(self.mean, device=self.device, dtype=enc_norm.dtype)
        std = torch.as_tensor(self.std, device=self.device, dtype=enc_norm.dtype)
        enc_raw = enc_norm * std + mean
        idx_np = idx.detach().cpu().numpy().astype(np.int64)
        return enc_raw, labels, x_mark, idx_np

    def _unpack_item(self, item):
        if not self.train_set.use_timestamps:
            enc, labels, _, idx = item
            x_mark = None
        else:
            enc, labels, _, x_mark, _, idx = item
            x_mark = x_mark.float().to(self.device)
        enc_norm = enc.float().to(self.device).permute(0, 2, 1)
        labels = labels.float().to(self.device).permute(0, 2, 1)
        mean = torch.as_tensor(self.mean, device=self.device, dtype=enc_norm.dtype)
        std = torch.as_tensor(self.std, device=self.device, dtype=enc_norm.dtype)
        enc_raw = enc_norm * std + mean
        idx_np = idx.detach().cpu().numpy().astype(np.int64)
        return enc_raw, labels, x_mark, idx_np

    @torch.no_grad()
    def predict_dataset(self, model, dataset: TimeDataset) -> np.ndarray:
        loader = DataLoader(
            dataset, batch_size=int(self.cfg.eval_batch_size), shuffle=False, num_workers=0
        )
        outs = []
        model.eval()
        for batch in tqdm(loader, desc="Chronological forecast", dynamic_ncols=True):
            enc_raw, _, x_mark, _ = self._unpack_single(batch)
            outs.append(self._forward(model, enc_raw, x_mark).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    def fit_or_load_exposure(self, reuse: bool = False) -> None:
        # For the first BackTime run, prefer the already released FOGU bank. This
        # guarantees that OGSI tests the *same localization* rather than a reimplementation.
        external = Path(str(self.cfg.external_exposure_path)) if str(self.cfg.external_exposure_path) else None
        if reuse and self.exposure_path.exists():
            a = np.load(self.exposure_path)
            self.score_ratio = a["score_ratio"].astype(np.float32)
            self.reliability = a["reliability"].astype(np.float32)
            if self.exposure_summary_path.exists():
                self.exposure_summary = json.load(open(self.exposure_summary_path, "r"))
            print(f"[OGSI] Reusing own exposure bank: {self.exposure_path}")
            return

        if bool(self.cfg.prefer_external_exposure) and external is not None and external.exists():
            print(f"[OGSI] Reusing validated FOGU exposure bank: {external}")
            a = np.load(external)
            ratio = a["score_ratio"].astype(np.float32)
            if "reliable_weight" in a:
                reliability = a["reliable_weight"].astype(np.float32)
            else:
                reliability = score_ratio_to_reliability(ratio)
            if ratio.shape != (len(self.train_set), int(self.cfg.Dataset.num_of_vertices)):
                raise ValueError(f"external exposure shape {ratio.shape} incompatible with train set")
            summary = {
                "base_timestridefense_commit": BASE_COMMIT,
                "source": "validated FOGU exposure bank",
                "external_path": str(external),
                "origin_depth": self.origin_depth,
                "score_ratio": distribution_summary(ratio[self.origin_depth:]),
                "reliability": distribution_summary(reliability[self.origin_depth:]),
                "zero_reliability_rate": float(np.mean(reliability[self.origin_depth:] <= 0)),
            }
        else:
            print("[OGSI] Recomputing FOTR-v2 exposure over the poisoned training chronology.")
            preds = self.predict_dataset(self.victim, self.train_set)
            K = self.origin_depth
            available = np.arange(K, len(preds), dtype=np.int64)
            ncal = min(int(self.cfg.calibration_windows), len(available))
            pos = np.linspace(0, len(available) - 1, ncal, dtype=np.int64)
            cal_idx = available[pos]
            cal_stacks = build_chronological_forecast_stacks(preds, cal_idx, K)
            scale, threshold, cal_summary = calibrate_exposure(
                cal_stacks,
                ExposureConfig(
                    sweep_depth=K,
                    calibration_fpr=float(self.cfg.calibration_fpr),
                    scale_floor_ratio=float(self.cfg.scale_floor_ratio),
                ),
            )
            ratio = np.zeros((len(preds), preds.shape[-1]), dtype=np.float32)
            # Boundary windows have no complete K-origin path; assign neutral reliability.
            ratio[:K] = 0.0
            chunk = int(self.cfg.exposure_chunk_size)
            for s in tqdm(range(0, len(available), chunk), desc="FOTR-v2 training exposure", dynamic_ncols=True):
                idx = available[s:s + chunk]
                stacks = build_chronological_forecast_stacks(preds, idx, K)
                score = fotr_v2_scores_numpy(stacks, scale)
                ratio[idx] = score / np.maximum(threshold[None, :], 1e-6)
            reliability = score_ratio_to_reliability(ratio)
            summary = {
                "base_timestridefense_commit": BASE_COMMIT,
                "source": "recomputed FOTR-v2 exposure",
                "origin_depth": K,
                "calibration": cal_summary,
                "score_ratio": distribution_summary(ratio[available]),
                "reliability": distribution_summary(reliability[available]),
                "zero_reliability_rate": float(np.mean(reliability[available] <= 0)),
            }

        np.savez_compressed(
            self.exposure_path,
            score_ratio=ratio.astype(np.float32),
            reliability=reliability.astype(np.float16),
        )
        with open(self.exposure_summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        self.score_ratio = ratio
        self.reliability = reliability.astype(np.float32)
        self.exposure_summary = summary
        print("[OGSI][exposure]\n" + json.dumps(summary, indent=2))

    def _weighted_supervised_epoch(self, model, epoch: int, prefix: str, optimizer) -> Dict[str, float]:
        if self.reliability is None:
            raise RuntimeError("exposure bank not loaded")
        loader = DataLoader(
            self.train_set, batch_size=int(self.cfg.batch_size), shuffle=True, num_workers=0
        )
        model.train()
        rows = []
        pbar = tqdm(loader, desc=f"{prefix} {epoch}", dynamic_ncols=True)
        for batch in pbar:
            enc_raw, labels, x_mark, idx = self._unpack_single(batch)
            w = torch.as_tensor(
                self.reliability[idx], device=self.device, dtype=labels.dtype
            )
            optimizer.zero_grad(set_to_none=True)
            pred = self._forward(model, enc_raw, x_mark)
            loss_grid = F.smooth_l1_loss(pred, labels, reduction="none").mean(dim=1)  # [B,C]
            denom = w.sum().clamp_min(1.0)
            loss = (w * loss_grid).sum() / denom
            loss.backward()
            optimizer.step()
            rows.append([float(loss.detach().cpu()), float(w.mean().detach().cpu())])
            pbar.set_postfix(loss=f"{rows[-1][0]:.3f}", w=f"{rows[-1][1]:.3f}")
        a = np.asarray(rows, dtype=np.float64)
        return {
            "phase": prefix,
            "epoch": int(epoch),
            "loss": float(np.mean(a[:, 0])),
            "mean_reliability": float(np.mean(a[:, 1])),
        }

    def warmup_fresh_model(self) -> Tuple[torch.nn.Module, list]:
        seed_torch(int(self.cfg.seed))
        model = MODEL_MAP[self.cfg.model_name](self.cfg.Model).to(self.device)
        opt = optim.Adam(model.parameters(), lr=float(self.cfg.learning_rate))
        history = []
        for epoch in range(1, int(self.cfg.warmup_epochs) + 1):
            rec = self._weighted_supervised_epoch(model, epoch, "warmup", opt)
            history.append(rec)
            print("[OGSI][warmup]", json.dumps(rec))
        return model, history

    def fit_or_load_revision_envelope(self, model, reuse: bool = False) -> None:
        if reuse and self.revision_path.exists() and self.revision_summary_path.exists():
            a = np.load(self.revision_path)
            self.rev_center = a["center"].astype(np.float32)
            self.rev_radius = a["radius"].astype(np.float32)
            self.revision_summary = json.load(open(self.revision_summary_path, "r"))
            print(f"[OGSI] Reusing revision envelope: {self.revision_path}")
            return
        if self.reliability is None:
            raise RuntimeError("exposure bank not ready")
        print("[OGSI] Calibrating normal adjacent-origin revision envelope after warm-up.")
        preds = self.predict_dataset(model, self.train_set)
        center, scale, radius, summary = calibrate_revision_envelope(
            preds,
            self.reliability,
            calibration_fpr=float(self.cfg.calibration_fpr),
            scale_floor_ratio=float(self.cfg.revision_scale_floor_ratio),
        )
        summary.update({
            "base_timestridefense_commit": BASE_COMMIT,
            "source_model": "fresh reliability-weighted warm-up model",
        })
        np.savez_compressed(
            self.revision_path,
            center=center.astype(np.float32),
            scale=scale.astype(np.float32),
            radius=radius.astype(np.float32),
        )
        with open(self.revision_summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        self.rev_center = center
        self.rev_radius = radius
        self.revision_summary = summary
        print("[OGSI][revision]\n" + json.dumps(summary, indent=2))

    def _ogsi_epoch(self, model, epoch: int, optimizer, filter_only: bool) -> Dict[str, float]:
        if self.reliability is None or self.rev_center is None or self.rev_radius is None:
            raise RuntimeError("OGSI calibration not ready")
        loader = DataLoader(
            self.pair_set, batch_size=int(self.cfg.batch_size), shuffle=True, num_workers=0
        )
        center = torch.as_tensor(self.rev_center, device=self.device, dtype=torch.float32)
        radius = torch.as_tensor(self.rev_radius, device=self.device, dtype=torch.float32)
        model.train()
        rows = []
        pbar = tqdm(loader, desc=f"OGSI {epoch}/{self.cfg.ogsi_epochs}", dynamic_ncols=True)
        for cur_item, prev_item in pbar:
            cur_x, cur_y, cur_mark, cur_idx = self._unpack_item(cur_item)
            prev_x, _, prev_mark, prev_idx = self._unpack_item(prev_item)
            cur_w = torch.as_tensor(
                self.reliability[cur_idx], device=self.device, dtype=cur_y.dtype
            )
            prev_w = torch.as_tensor(
                self.reliability[prev_idx], device=self.device, dtype=cur_y.dtype
            )

            optimizer.zero_grad(set_to_none=True)
            cur_pred = self._forward(model, cur_x, cur_mark)
            sup_bc = F.smooth_l1_loss(cur_pred, cur_y, reduction="none").mean(dim=1)

            if filter_only:
                # Exact primary-objective ablation: remove only the invariance term.
                loss = (cur_w * sup_bc).mean()
                inv_bc = torch.zeros_like(sup_bc)
                gate = torch.zeros_like(cur_w)
                excess_mean = torch.tensor(0.0, device=self.device)
            else:
                # The anchor is deliberately a no-gradient earlier-origin prediction.
                with torch.no_grad():
                    prev_pred = self._forward(model, prev_x, prev_mark)
                inv_bc, excess = bounded_origin_invariance_loss(
                    cur_pred, prev_pred, center.to(cur_pred.dtype), radius.to(cur_pred.dtype)
                )
                loss, diag = ogsi_mix_loss(sup_bc, inv_bc, cur_w, prev_w)
                gate = diag["invariance_gate"]
                excess_mean = excess.mean()

            loss.backward()
            optimizer.step()
            rows.append([
                float(loss.detach().cpu()),
                float((cur_w * sup_bc).mean().detach().cpu()),
                float((gate * inv_bc).mean().detach().cpu()),
                float(cur_w.mean().detach().cpu()),
                float(gate.mean().detach().cpu()),
                float(excess_mean.detach().cpu()),
            ])
            pbar.set_postfix(
                loss=f"{rows[-1][0]:.3f}",
                sup=f"{rows[-1][1]:.3f}",
                inv=f"{rows[-1][2]:.3f}",
                gate=f"{rows[-1][4]:.3f}",
            )
        a = np.asarray(rows, dtype=np.float64)
        return {
            "phase": "filter_only" if filter_only else "ogsi",
            "epoch": int(epoch),
            "loss": float(np.mean(a[:, 0])),
            "weighted_supervised_mean": float(np.mean(a[:, 1])),
            "weighted_invariance_mean": float(np.mean(a[:, 2])),
            "reliability_mean": float(np.mean(a[:, 3])),
            "invariance_gate_mean": float(np.mean(a[:, 4])),
            "revision_excess_mean": float(np.mean(a[:, 5])),
        }

    def train(self, reuse_revision_envelope: bool, filter_only: bool) -> None:
        model, history = self.warmup_fresh_model()
        self.fit_or_load_revision_envelope(model, reuse=reuse_revision_envelope)
        opt = optim.Adam(model.parameters(), lr=float(self.cfg.learning_rate))
        for epoch in range(1, int(self.cfg.ogsi_epochs) + 1):
            rec = self._ogsi_epoch(model, epoch, opt, filter_only=filter_only)
            history.append(rec)
            print("[OGSI][train]", json.dumps(rec))
        torch.save(model.state_dict(), self.final_ckpt)
        with open(self.output_dir / "ogsi_training_history.json", "w") as f:
            json.dump(history, f, indent=2)
        self.model = model.eval()

    def load_trained(self) -> None:
        if not self.final_ckpt.exists():
            raise FileNotFoundError(self.final_ckpt)
        self.model = MODEL_MAP[self.cfg.model_name](self.cfg.Model).to(self.device)
        self.model.load_state_dict(torch.load(self.final_ckpt, map_location=self.device))
        self.model.eval()

    @torch.no_grad()
    def _predict_histories(self, model, histories: np.ndarray, marks=None) -> np.ndarray:
        x = torch.as_tensor(histories, device=self.device, dtype=torch.float32)
        mt = None if marks is None else torch.as_tensor(marks, device=self.device, dtype=torch.float32)
        outs = []
        bs = int(self.cfg.eval_batch_size)
        model.eval()
        for s in range(0, len(x), bs):
            xm = None if mt is None else mt[s:s + bs]
            outs.append(self._forward(model, x[s:s + bs], xm).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32)

    @torch.no_grad()
    def evaluate(self, filter_only: bool) -> Dict[str, float]:
        if self.model is None:
            raise RuntimeError("trained model not ready")

        # Attack metadata is deliberately opened only after the checkpoint is fixed.
        attack_dict = torch.load(self.attack_path, map_location="cpu")
        feat = attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist = np.transpose(feat, (0, 2, 1)).astype(np.float32)
        indices = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        clean_hist = np.stack([
            self.test_raw_2d[i:i + int(self.cfg.seq_len)] for i in indices
        ], axis=0).astype(np.float32)

        marks = None
        if self.test_set.use_timestamps:
            marks = np.stack([
                self.test_set.timestamps[int(i):int(i) + int(self.cfg.seq_len)].numpy()
                for i in indices
            ], axis=0).astype(np.float32)

        raw_a = self._predict_histories(self.victim, attacked_hist, marks)
        raw_c = self._predict_histories(self.victim, clean_hist, marks)
        new_a = self._predict_histories(self.model, attacked_hist, marks)
        new_c = self._predict_histories(self.model, clean_hist, marks)

        clean_targets = attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:
            clean_targets = np.transpose(clean_targets, (0, 2, 1)).astype(np.float32)
        attack_targets = attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0, 2, 1)).astype(np.float32)

        # Evaluation-only attack metadata starts here.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = min(int(attack_dict["pattern_len"].item()), int(self.cfg.pred_len))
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
            "method": "OGSI filter-only ablation" if filter_only else "OGSI origin-guided selective invariance",
            "raw_clean_mae": raw_clean,
            "defended_clean_mae": new_clean,
            "clean_mae_delta": new_clean - raw_clean,
            "raw_attack_mae": raw_attack,
            "defended_attack_mae": new_attack,
            "attack_mae_gain": new_attack - raw_attack,
            "raw_nonattacked_mae_on_triggered_inputs": raw_non,
            "defended_nonattacked_mae_on_triggered_inputs": new_non,
            "nonattacked_mae_delta": new_non - raw_non,
            "MAE_C_undefended": tg["MAE_C_undefended"],
            "MAE_P_undefended": tg["MAE_P_undefended"],
            "MAE_C": tg["MAE_C"],
            "MAE_P": tg["MAE_P"],
            "rho_MAE_C": tg["rho_MAE_C"],
            "rho_MAE_P": tg["rho_MAE_P"],
            "FDER": tg["FDER"],
            "exposure": self.exposure_summary,
            "revision_envelope": self.revision_summary,
        }
        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(self.output_dir / "timeguard_metrics.json", "w") as f:
            json.dump({k: summary[k] for k in [
                "MAE_C_undefended", "MAE_P_undefended", "MAE_C", "MAE_P",
                "rho_MAE_C", "rho_MAE_P", "FDER",
            ]}, f, indent=2)
        print("\n[OGSI] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary

    def run(self, reuse_exposure=False, reuse_revision_envelope=False, reuse_trained=False, filter_only=False):
        started = time.perf_counter()
        self.ensure_victim()
        self.fit_or_load_exposure(reuse=reuse_exposure)
        if reuse_trained:
            self.load_trained()
            # Revision summary is optional for evaluation-only reuse.
            if self.revision_summary_path.exists():
                self.revision_summary = json.load(open(self.revision_summary_path, "r"))
        else:
            self.train(reuse_revision_envelope=reuse_revision_envelope, filter_only=filter_only)
        result = self.evaluate(filter_only=filter_only)
        result["wall_clock_seconds_including_setup"] = float(time.perf_counter() - started)
        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(result, f, indent=2)
        return result


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[OGSI] device:", device)
    TimeGuardOGSI(cfg, device).run(
        reuse_exposure=bool(args.reuse_exposure),
        reuse_revision_envelope=bool(args.reuse_revision_envelope),
        reuse_trained=bool(args.reuse_trained),
        filter_only=bool(args.filter_only),
    )


if __name__ == "__main__":
    main()
