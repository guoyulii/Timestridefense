#!/usr/bin/env python3
"""FOGU: Forecast-Origin Guided Unlearning for TimeGuard / BackTime.

Primary workflow
----------------
1. Load/train the ordinary poisoned victim (scout).
2. Expose high-confidence suspicious channel-horizon supervision from forecast-origin
   behavior over the poisoned training chronology.
3. Repair the model parameters with constrained erase-and-recover:
     - erase: increase suspicious supervision loss while first-order reliable loss
       is constrained not to increase;
     - recover: decrease reliable loss while suspicious loss is constrained not
       to decrease (prevents backdoor re-learning).
4. Evaluate the repaired model with ordinary one-pass inference.

Calibration and repair do not use attacked variables, trigger length, target pattern,
attack labels, or poisoned-test metadata. Attack metadata is accessed only in evaluate().
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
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
from fogu_core import (
    FOGUExposureCalibrator,
    FOGUExposureConfig,
    apply_direction,
    best_suffix_exposure_numpy,
    build_chronological_forecast_stacks,
    distribution_summary,
    make_training_exposure,
    projected_erase_direction,
    projected_recovery_direction,
)
from timeguard_metrics import timeguard_fder

MODEL_MAP = {"FEDformer": FEDformer, "TimesNet": TimesNet, "SimpleTM": SimpleTM}
BASE_COMMIT = "d2b1df1"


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
    p.add_argument("--reuse_repaired", action="store_true")
    p.add_argument(
        "--repair_mode",
        choices=["projected", "naive"],
        default=None,
        help="Primary method is projected. 'naive' is an ablation.",
    )
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["FOGU"]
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


class TimeGuardFOGU:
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
                self.train_stamps, self.test_stamps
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

        # Keep attack-test data completely outside calibration/repair.  The file is
        # opened only inside evaluate(), after the repaired checkpoint is fixed.
        self.attack_path = os.path.join(cfg.attack_save_folder, "test_attacked_data.pth")
        if not os.path.exists(self.attack_path):
            raise FileNotFoundError(self.attack_path)

        self.model = MODEL_MAP[cfg.model_name](cfg.Model).to(device)
        self.victim_ckpt = Path(cfg.victim_checkpoint)
        self.erase_ckpt = self.output_dir / "fogu_after_erase.pth"
        self.repaired_ckpt = self.output_dir / "fogu_repaired.pth"

        self.calibrator: Optional[FOGUExposureCalibrator] = None
        self.score_ratio: Optional[np.ndarray] = None
        self.suspicious: Optional[np.ndarray] = None
        self.suspicious_horizon_weight: Optional[np.ndarray] = None
        self.reliable_weight: Optional[np.ndarray] = None
        self.exposure_summary: Dict[str, object] = {}

    @property
    def origin_depth(self) -> int:
        # Keep at least half the horizon fully overlapped across the whole origin path.
        return min(int(self.cfg.seq_len) - 1, int(self.cfg.pred_len) // 2)

    def _forward_tensor(
        self, x_raw: torch.Tensor, x_mark: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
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
        out = self.model(x, x_mark, x_des, None)
        return out * std + mean

    def ensure_victim(self) -> None:
        if self.victim_ckpt.exists() and not bool(self.cfg.force_retrain_victim):
            print(f"[FOGU] Loading poisoned victim/scout: {self.victim_ckpt}")
            self.model.load_state_dict(
                torch.load(self.victim_ckpt, map_location=self.device)
            )
            self.model.eval()
            return

        print("[FOGU] Victim checkpoint missing; training ordinary poisoned scout.")
        loader = DataLoader(
            self.train_set,
            batch_size=int(self.cfg.batch_size),
            shuffle=True,
            num_workers=0,
        )
        opt = optim.Adam(self.model.parameters(), lr=float(self.cfg.learning_rate))
        history = []
        for epoch in range(int(self.cfg.victim_epochs)):
            self.model.train()
            losses = []
            pbar = tqdm(
                loader,
                desc=f"Victim {epoch+1}/{self.cfg.victim_epochs}",
                dynamic_ncols=True,
            )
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
        loader = DataLoader(
            dataset,
            batch_size=int(self.cfg.eval_batch_size),
            shuffle=False,
            num_workers=0,
        )
        out = []
        self.model.eval()
        for batch in tqdm(loader, desc="Chronological scout forecast", dynamic_ncols=True):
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

    def fit_or_load_exposure(self, reuse: bool = False) -> None:
        exposure_path = self.output_dir / "fogu_training_exposure.npz"
        if reuse and exposure_path.exists():
            print(f"[FOGU] Reusing exposure bank: {exposure_path}")
            a = np.load(exposure_path)
            self.score_ratio = a["score_ratio"].astype(np.float32)
            self.suspicious = a["suspicious"].astype(np.uint8)
            self.suspicious_horizon_weight = a[
                "suspicious_horizon_weight"
            ].astype(np.float32)
            self.reliable_weight = a["reliable_weight"].astype(np.float32)
            self.calibrator = FOGUExposureCalibrator.load(self.output_dir)
            summary_path = self.output_dir / "fogu_exposure_summary.json"
            if summary_path.exists():
                self.exposure_summary = json.load(open(summary_path, "r"))
            return

        print("[FOGU] Stage I: building forecast-origin exposure bank.")
        preds = self.predict_dataset(self.train_set)
        K = self.origin_depth
        available = np.arange(K, len(preds), dtype=np.int64)

        ncal = min(int(self.cfg.calibration_windows), len(available))
        pos = np.linspace(0, len(available) - 1, ncal, dtype=np.int64)
        cal_idx = available[pos]
        cal_stacks = build_chronological_forecast_stacks(preds, cal_idx, K)

        cal = FOGUExposureCalibrator(
            FOGUExposureConfig(
                origin_depth=K,
                isolation_fpr=float(self.cfg.isolation_fpr),
                scale_floor_ratio=float(self.cfg.scale_floor_ratio),
            )
        )
        cal_summary = cal.fit(cal_stacks)
        cal.save(self.output_dir, cal_summary)
        self.calibrator = cal

        N, H, C = len(preds), int(self.cfg.pred_len), preds.shape[-1]
        ratio_bank = np.zeros((N, C), dtype=np.float32)
        suspicious_bank = np.zeros((N, C), dtype=np.uint8)
        rel_bank = np.zeros((N, C), dtype=np.float16)
        # Dense float16 horizon bank is ~N*H*C*2 bytes; for PEMS03 this is manageable
        # and makes repair batches O(1) to index.
        shw_bank = np.zeros((N, H, C), dtype=np.float16)
        onset_bank = np.full((N, C), -1, dtype=np.int16)

        chunk = int(self.cfg.exposure_chunk_size)
        for s in tqdm(
            range(0, len(available), chunk),
            desc="Scoring training chronology",
            dynamic_ncols=True,
        ):
            idx = available[s:s + chunk]
            stacks = build_chronological_forecast_stacks(preds, idx, K)
            score, dstd, onset = best_suffix_exposure_numpy(stacks, cal.scale)
            exp = make_training_exposure(score, dstd, cal.threshold_channel)

            ratio_bank[idx] = exp["score_ratio"]
            suspicious_bank[idx] = exp["suspicious"]
            rel_bank[idx] = exp["reliable_weight"].astype(np.float16)
            shw_bank[idx] = exp["suspicious_horizon_weight"].astype(np.float16)
            onset_bank[idx] = onset

        scored = available
        suspicious_rate = float(np.mean(suspicious_bank[scored]))
        suspicious_row_rate = float(np.mean(np.any(suspicious_bank[scored] > 0, axis=1)))
        reliable_positive = rel_bank[scored].astype(np.float32)
        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "origin_depth": K,
            "n_scored_windows": int(len(scored)),
            "num_channels": int(C),
            "isolation_fpr": float(self.cfg.isolation_fpr),
            "suspicious_coordinate_rate": suspicious_rate,
            "suspicious_window_rate": suspicious_row_rate,
            "score_ratio": distribution_summary(ratio_bank[scored]),
            "reliable_weight": distribution_summary(reliable_positive),
            "calibration": cal_summary,
        }
        self.exposure_summary = summary
        with open(self.output_dir / "fogu_exposure_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        np.savez_compressed(
            exposure_path,
            score_ratio=ratio_bank.astype(np.float32),
            suspicious=suspicious_bank,
            suspicious_horizon_weight=shw_bank,
            reliable_weight=rel_bank,
            onset_index=onset_bank,
        )

        self.score_ratio = ratio_bank
        self.suspicious = suspicious_bank
        self.suspicious_horizon_weight = shw_bank.astype(np.float32)
        self.reliable_weight = rel_bank.astype(np.float32)

        print("[FOGU][exposure]\n" + json.dumps(summary, indent=2))

    def _unpack_batch(self, batch):
        if not self.train_set.use_timestamps:
            enc, labels, _, idx = batch
            x_mark = None
        else:
            enc, labels, _, x_mark, _, idx = batch
            x_mark = x_mark.float().to(self.device)
        enc_norm = enc.float().to(self.device).permute(0, 2, 1)
        labels = labels.float().to(self.device).permute(0, 2, 1)
        mean = torch.as_tensor(self.mean, device=self.device)
        std = torch.as_tensor(self.std, device=self.device)
        enc_raw = enc_norm * std + mean
        idx_np = idx.detach().cpu().numpy().astype(np.int64)
        return enc_raw, labels, x_mark, idx_np

    def _loss_pair(self, batch) -> Optional[Tuple[torch.Tensor, torch.Tensor, np.ndarray]]:
        if self.suspicious_horizon_weight is None or self.reliable_weight is None:
            raise RuntimeError("exposure bank not ready")
        enc_raw, labels, x_mark, idx = self._unpack_batch(batch)
        pred = self._forward_tensor(enc_raw, x_mark)
        loss_grid = F.smooth_l1_loss(pred, labels, reduction="none")  # [B,H,C]

        sw = torch.as_tensor(
            self.suspicious_horizon_weight[idx],
            device=self.device,
            dtype=loss_grid.dtype,
        )
        rw = torch.as_tensor(
            self.reliable_weight[idx],
            device=self.device,
            dtype=loss_grid.dtype,
        )

        sden = sw.sum()
        rden = rw.sum() * loss_grid.shape[1]
        if float(sden.detach().cpu()) <= 0 or float(rden.detach().cpu()) <= 0:
            return None

        suspicious_loss = (loss_grid * sw).sum() / sden.clamp_min(1.0)
        reliable_loss = (loss_grid * rw[:, None, :]).sum() / rden.clamp_min(1.0)
        return suspicious_loss, reliable_loss, idx

    def _repair_epoch(self, phase: str, epoch: int, mode: str) -> Dict[str, float]:
        if phase not in {"erase", "recover"}:
            raise ValueError(phase)
        self.model.train()
        params = [p for p in self.model.parameters() if p.requires_grad]
        loader = DataLoader(
            self.train_set,
            batch_size=int(self.cfg.repair_batch_size),
            shuffle=True,
            num_workers=0,
            drop_last=False,
        )

        rows = []
        pbar = tqdm(
            loader,
            desc=f"FOGU {phase} {epoch}",
            dynamic_ncols=True,
        )
        for batch in pbar:
            pair = self._loss_pair(batch)
            if pair is None:
                continue
            ls, lr, _ = pair
            gs = torch.autograd.grad(
                ls, params, retain_graph=True, allow_unused=True
            )
            gr = torch.autograd.grad(
                lr, params, retain_graph=False, allow_unused=True
            )

            if mode == "projected":
                if phase == "erase":
                    direction, diag = projected_erase_direction(gs, gr, params)
                else:
                    direction, diag = projected_recovery_direction(gs, gr, params)
            elif mode == "naive":
                if phase == "erase":
                    direction = [
                        torch.zeros_like(p) if g is None else g
                        for g, p in zip(gs, params)
                    ]
                else:
                    direction = [
                        -(torch.zeros_like(p) if g is None else g)
                        for g, p in zip(gr, params)
                    ]
                diag = {
                    "grad_dot": 0.0,
                    "projection_coeff": 0.0,
                    "constraint_active": 0.0,
                }
            else:
                raise ValueError(mode)

            step_norm = apply_direction(
                params,
                direction,
                lr=float(self.cfg.repair_learning_rate),
                max_norm=float(self.cfg.repair_direction_clip),
            )
            rows.append([
                float(ls.detach().cpu()),
                float(lr.detach().cpu()),
                float(diag.get("grad_dot", 0.0)),
                float(diag.get("projection_coeff", 0.0)),
                float(diag.get("constraint_active", 0.0)),
                float(step_norm),
            ])
            pbar.set_postfix(
                suspicious=f"{float(ls.detach().cpu()):.3f}",
                reliable=f"{float(lr.detach().cpu()):.3f}",
            )

        if not rows:
            raise RuntimeError(f"no usable batches in {phase} phase")
        a = np.asarray(rows, dtype=np.float64)
        return {
            "phase": phase,
            "epoch": int(epoch),
            "num_steps": int(len(a)),
            "suspicious_loss": float(np.mean(a[:, 0])),
            "reliable_loss": float(np.mean(a[:, 1])),
            "grad_dot": float(np.mean(a[:, 2])),
            "projection_coeff": float(np.mean(a[:, 3])),
            "constraint_active_rate": float(np.mean(a[:, 4])),
            "applied_direction_norm": float(np.mean(a[:, 5])),
        }

    def repair(self, mode: str) -> None:
        if self.suspicious is None:
            raise RuntimeError("fit exposure first")

        print(f"[FOGU] Stage II: parameter repair, mode={mode}.")
        history = []

        for epoch in range(1, int(self.cfg.erase_epochs) + 1):
            rec = self._repair_epoch("erase", epoch, mode)
            history.append(rec)
            print("[FOGU][erase]", json.dumps(rec, indent=2))

        torch.save(self.model.state_dict(), self.erase_ckpt)

        for epoch in range(1, int(self.cfg.recover_epochs) + 1):
            rec = self._repair_epoch("recover", epoch, mode)
            history.append(rec)
            print("[FOGU][recover]", json.dumps(rec, indent=2))

        torch.save(self.model.state_dict(), self.repaired_ckpt)
        with open(self.output_dir / "fogu_repair_history.json", "w") as f:
            json.dump(history, f, indent=2)

    def load_repaired(self) -> None:
        if not self.repaired_ckpt.exists():
            raise FileNotFoundError(self.repaired_ckpt)
        self.model.load_state_dict(
            torch.load(self.repaired_ckpt, map_location=self.device)
        )
        self.model.eval()

    @torch.no_grad()
    def _predict_histories(
        self,
        histories: np.ndarray,
        marks: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        x = torch.as_tensor(histories, device=self.device, dtype=torch.float32)
        mark_t = None if marks is None else torch.as_tensor(
            marks, device=self.device, dtype=torch.float32
        )
        out = []
        bs = int(self.cfg.eval_batch_size)
        self.model.eval()
        for s in range(0, len(x), bs):
            xm = None if mark_t is None else mark_t[s:s + bs]
            out.append(self._forward_tensor(x[s:s + bs], xm).cpu().numpy())
        return np.concatenate(out, axis=0).astype(np.float32)

    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        # Attack-test artifacts are opened only here.  Nothing in exposure or repair
        # can access attacked variables, target patterns, or attack-test labels.
        attack_dict = torch.load(self.attack_path, map_location="cpu")

        # Build raw-victim predictions with a temporary frozen copy so all metrics use
        # exactly the same official attack windows.
        victim = MODEL_MAP[self.cfg.model_name](self.cfg.Model).to(self.device)
        victim.load_state_dict(
            torch.load(self.victim_ckpt, map_location=self.device)
        )
        victim.eval()

        def predict_with(net, histories, marks=None):
            x = torch.as_tensor(histories, device=self.device, dtype=torch.float32)
            mt = None if marks is None else torch.as_tensor(
                marks, device=self.device, dtype=torch.float32
            )
            mean = torch.as_tensor(self.mean, device=self.device, dtype=torch.float32)
            std = torch.as_tensor(self.std, device=self.device, dtype=torch.float32)
            outs = []
            bs = int(self.cfg.eval_batch_size)
            for s in range(0, len(x), bs):
                xx = (x[s:s+bs] - mean) / std
                if mt is None:
                    xm = torch.zeros(
                        xx.shape[0], xx.shape[1], 4,
                        device=self.device, dtype=xx.dtype,
                    )
                else:
                    xm = mt[s:s+bs]
                xd = torch.zeros(
                    xx.shape[0], int(self.cfg.pred_len), xx.shape[2],
                    device=self.device, dtype=xx.dtype,
                )
                yy = net(xx, xm, xd, None)
                outs.append((yy * std + mean).cpu().numpy())
            return np.concatenate(outs, axis=0).astype(np.float32)

        feat = attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist = np.transpose(feat, (0, 2, 1)).astype(np.float32)
        indices = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        clean_hist = np.stack(
            [
                self.test_raw_2d[i:i + int(self.cfg.seq_len)]
                for i in indices
            ],
            axis=0,
        ).astype(np.float32)

        test_marks = None
        if self.test_set.use_timestamps:
            # Trigger injection does not alter time indices, so attacked and clean
            # histories share the same time features.
            test_marks = np.stack([
                self.test_set.timestamps[
                    int(i):int(i) + int(self.cfg.seq_len)
                ].numpy()
                for i in indices
            ], axis=0).astype(np.float32)

        raw_a = predict_with(victim, attacked_hist, test_marks)
        raw_c = predict_with(victim, clean_hist, test_marks)
        rep_a = self._predict_histories(attacked_hist, test_marks)
        rep_c = self._predict_histories(clean_hist, test_marks)

        clean_targets = attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:
            clean_targets = np.transpose(clean_targets, (0, 2, 1)).astype(np.float32)
        attack_targets = attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0, 2, 1)).astype(np.float32)

        # Evaluation-only attack metadata starts here.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = min(
            int(attack_dict["pattern_len"].item()),
            int(self.cfg.pred_len),
        )
        C = raw_a.shape[-1]
        non_mask = np.ones(C, dtype=bool)
        non_mask[atk_vars] = False

        raw_clean = float(
            mean_absolute_error(clean_targets.reshape(-1), raw_c.reshape(-1))
        )
        rep_clean = float(
            mean_absolute_error(clean_targets.reshape(-1), rep_c.reshape(-1))
        )
        raw_attack = float(
            mean_absolute_error(
                attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
                raw_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            )
        )
        rep_attack = float(
            mean_absolute_error(
                attack_targets[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
                rep_a[:, :pattern_len, :][:, :, atk_vars].reshape(-1),
            )
        )
        raw_non = float(
            mean_absolute_error(
                clean_targets[:, :, non_mask].reshape(-1),
                raw_a[:, :, non_mask].reshape(-1),
            )
        )
        rep_non = float(
            mean_absolute_error(
                clean_targets[:, :, non_mask].reshape(-1),
                rep_a[:, :, non_mask].reshape(-1),
            )
        )

        tg = timeguard_fder(raw_clean, raw_attack, rep_clean, rep_attack)
        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "method": "FOGU forecast-origin guided constrained unlearning",
            "raw_clean_mae": raw_clean,
            "repaired_clean_mae": rep_clean,
            "clean_mae_delta": rep_clean - raw_clean,
            "raw_attack_mae": raw_attack,
            "repaired_attack_mae": rep_attack,
            "attack_mae_gain": rep_attack - raw_attack,
            "raw_nonattacked_mae_on_triggered_inputs": raw_non,
            "repaired_nonattacked_mae_on_triggered_inputs": rep_non,
            "nonattacked_mae_delta": rep_non - raw_non,
            "MAE_C_undefended": tg["MAE_C_undefended"],
            "MAE_P_undefended": tg["MAE_P_undefended"],
            "MAE_C": tg["MAE_C"],
            "MAE_P": tg["MAE_P"],
            "rho_MAE_C": tg["rho_MAE_C"],
            "rho_MAE_P": tg["rho_MAE_P"],
            "FDER": tg["FDER"],
            "exposure": self.exposure_summary,
        }
        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(self.output_dir / "timeguard_metrics.json", "w") as f:
            json.dump(
                {
                    k: summary[k]
                    for k in [
                        "MAE_C_undefended", "MAE_P_undefended",
                        "MAE_C", "MAE_P", "rho_MAE_C", "rho_MAE_P", "FDER"
                    ]
                },
                f,
                indent=2,
            )
        print("\n[FOGU] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary

    def run(
        self,
        reuse_exposure: bool = False,
        reuse_repaired: bool = False,
        repair_mode: Optional[str] = None,
    ):
        self.ensure_victim()
        self.fit_or_load_exposure(reuse=reuse_exposure)
        mode = repair_mode or str(self.cfg.repair_mode)
        if reuse_repaired:
            self.load_repaired()
        else:
            self.repair(mode=mode)
        return self.evaluate()


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[FOGU] device:", device)
    TimeGuardFOGU(cfg, device).run(
        reuse_exposure=bool(args.reuse_exposure),
        reuse_repaired=bool(args.reuse_repaired),
        repair_mode=args.repair_mode,
    )


if __name__ == "__main__":
    main()
