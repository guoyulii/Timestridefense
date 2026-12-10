#!/usr/bin/env python3
"""FIRE-v2: Channel-resolved learned observation acceptance for TimeGuard/BackTime.

Designed against Timestridefense commit 78277149a3d3d04860cf59ce6f4979a59ef2b5cb.

Required companion files in the upstream TimeGuard root:
  - defense_fire.py                 (current Timestridefense FIRE adapter)
  - fire_core.py                    (current Timestridefense FIRE core)
  - fire_channel_diag.py            (current channel calibrator)
  - fire_v2_core.py                 (this patch)

FIRE-v2 never uses BackTime attack metadata for scoring, gate learning, or prediction.
atk_vars/pattern_len/attack targets are accessed only after predictions for official metrics.
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from easydict import EasyDict as edict
from sklearn.metrics import mean_absolute_error, roc_auc_score, average_precision_score
from tqdm import tqdm

from defense_fire import TimeGuardFIRE, seed_torch
from fire_core import build_backward_origin_histories, collect_adjacent_transition_arrays
from fire_channel_diag import ChannelFIRECalibrator, ChannelFIREConfig
from fire_v2_core import (
    FIREv2GateConfig,
    MonotoneObservationGate,
    gate_distribution,
    origin_self_contrast,
    robust_trimmed_mean,
    save_gate_checkpoint,
    write_json,
)

EPS = 1e-8
BASE_COMMIT = "78277149a3d3d04860cf59ce6f4979a59ef2b5cb"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--defense_config_path", required=True)
    p.add_argument("--output_dir", default=None)
    p.add_argument("--reuse_gate", action="store_true", help="Load learned gate checkpoint if it exists.")
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    cfg = yaml.load(open(path, "r"), Loader=yaml.FullLoader)["FIRE_V2"]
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


def dist(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    return {
        "mean": float(np.mean(x)),
        "q01": float(np.quantile(x, 0.01)),
        "q05": float(np.quantile(x, 0.05)),
        "q10": float(np.quantile(x, 0.10)),
        "q25": float(np.quantile(x, 0.25)),
        "q50": float(np.quantile(x, 0.50)),
        "q75": float(np.quantile(x, 0.75)),
        "q90": float(np.quantile(x, 0.90)),
        "q95": float(np.quantile(x, 0.95)),
        "q99": float(np.quantile(x, 0.99)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


class FIREv2Runner:
    def __init__(self, cfg, device: torch.device, output_dir: Path):
        self.cfg = cfg
        self.device = device
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Reuse exactly the current TimeGuard/BackTime data/model adapter from FIRE-v1.
        # Adapt FIRE-v2 config to the attributes expected by TimeGuardFIRE.
        base = edict(cfg.copy())
        base.output_dir = str(output_dir / "base_runtime")
        self.base = TimeGuardFIRE(base, device)
        self.model = self.base.model

        if self.base.train_stamps is not None or self.base.test_stamps is not None:
            raise NotImplementedError(
                "FIRE-v2 first implementation is validated for the current PEMS03 no-timestamp path. "
                "Do not silently run timestamp datasets until mark handling is added to the origin sweep."
            )

        self.channel_cal: ChannelFIRECalibrator | None = None
        self.gate: MonotoneObservationGate | None = None
        self.gate_ckpt = output_dir / "fire_v2_gate.pth"

    def ensure_artifacts(self):
        atk_folder = Path(self.cfg.attack_save_folder)
        required = [atk_folder / "poisoned_dataset.csv", atk_folder / "test_attacked_data.pth"]
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Missing BackTime attack artifacts: " + ", ".join(missing) +
                ". Re-run official BackTime only because the attack artifacts themselves are absent."
            )

        # TimeGuardFIRE loads the victim if present and otherwise trains an ordinary victim on the
        # already-poisoned dataset. It does NOT retrain the BackTime attacker.
        self.base.train_or_load_victim()
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def fit_channel_envelope(self) -> ChannelFIRECalibrator:
        print("[FIRE-v2] Fitting channel-resolved innovation-revision envelope...")
        train_preds = self.base.predict_dataset(self.base.train_set)
        innov, rev = collect_adjacent_transition_arrays(
            self.base.train_raw_2d, train_preds, int(self.cfg.seq_len)
        )
        ccfg = ChannelFIREConfig(
            n_bins=int(self.cfg.channel_bins),
            min_bin_count=int(self.cfg.min_bin_count),
            calibration_fpr=float(self.cfg.channel_calibration_fpr),
            scale_floor_ratio=float(self.cfg.scale_floor_ratio),
        )
        cal = ChannelFIRECalibrator(ccfg)
        summary = cal.fit(innov, rev)
        cal.save(self.output_dir)
        write_json(self.output_dir / "channel_calibration_summary.json", summary)
        self.channel_cal = cal
        print("[FIRE-v2][channel-calibration]", json.dumps(summary, indent=2))
        return cal

    def _build_sweep_batch(self, raw_series: np.ndarray, starts: np.ndarray) -> np.ndarray:
        K = int(self.cfg.sweep_depth)
        L = int(self.cfg.seq_len)
        out = []
        for idx in starts:
            cur = raw_series[int(idx): int(idx) + L]
            hs, _ = build_backward_origin_histories(cur, raw_series, int(idx), K)
            if len(hs) != K + 1:
                raise RuntimeError(f"Expected {K+1} histories for start {idx}, got {len(hs)}")
            out.append(np.stack(hs, axis=0))
        return np.stack(out, axis=0).astype(np.float32)  # [B,K+1,L,C]

    @torch.no_grad()
    def _raw_scores_for_histories(self, histories: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray], np.ndarray]:
        """Raw origin sweep -> forecasts, channel scores, self contrast."""
        if self.channel_cal is None:
            raise RuntimeError("channel calibrator not fitted")
        B, KP1, L, C = histories.shape
        H = int(self.cfg.pred_len)
        flat = histories.reshape(B * KP1, L, C)
        preds = self.base.forecast_histories_batch(flat).reshape(B, KP1, H, C)
        innov = histories[:, 1:, -1, :] - preds[:, :-1, 0, :]
        rev = preds[:, 1:, :-1, :] - preds[:, :-1, 1:, :]
        d = self.channel_cal.score_arrays(
            innov.reshape(-1, C), rev.reshape(-1, H - 1, C)
        )
        dd = {k: v.reshape(B, KP1 - 1, C) for k, v in d.items()}
        a = origin_self_contrast(dd["excess_z"])
        return preds.astype(np.float32), dd, a.astype(np.float32)

    def _apply_gate_differentiable(
        self,
        histories_np: np.ndarray,
        scores: Dict[str, np.ndarray],
        contrast_np: np.ndarray,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        """Sequentially accept/reject each newly entering channel observation.

        Gate features come from RAW origin sweeps. The accepted history is propagated through
        the frozen victim model, so rejecting one suspicious observation changes all later
        forecasts and all horizons naturally.
        """
        if self.gate is None or self.channel_cal is None:
            raise RuntimeError("gate/calibrator not ready")
        h = torch.as_tensor(histories_np[:, 0], device=self.device, dtype=torch.float32)
        pred_prev = self.base._forward_tensor(h)

        z = torch.as_tensor(scores["excess_z"], device=self.device, dtype=torch.float32)
        a = torch.as_tensor(contrast_np, device=self.device, dtype=torch.float32)
        expected_med = torch.as_tensor(scores["expected_revision_median"], device=self.device, dtype=torch.float32)
        expected_scale = torch.as_tensor(scores["expected_revision_scale"], device=self.device, dtype=torch.float32)
        rev_scale = torch.as_tensor(self.channel_cal.revision_scale, device=self.device, dtype=torch.float32)

        gates: List[torch.Tensor] = []
        envelope_z: List[torch.Tensor] = []
        for j in range(z.shape[1]):
            g = self.gate(z[:, j, :], a[:, j, :])  # [B,C]
            raw_new = torch.as_tensor(histories_np[:, j + 1, -1, :], device=self.device, dtype=torch.float32)
            anchor_new = pred_prev[:, 0, :]
            accepted_new = anchor_new + g * (raw_new - anchor_new)
            h = torch.cat([h[:, 1:, :], accepted_new[:, None, :]], dim=1)
            pred_cur = self.base._forward_tensor(h)

            rev_def = pred_cur[:, :-1, :] - pred_prev[:, 1:, :]
            r_std = rev_def / (rev_scale[None, :, :] + EPS)
            r_ch = torch.sqrt(torch.mean(r_std.square(), dim=1) + EPS)
            z_def = (r_ch - expected_med[:, j, :]) / (expected_scale[:, j, :] + EPS)

            gates.append(g)
            envelope_z.append(z_def)
            pred_prev = pred_cur
        return pred_prev, h, gates, envelope_z

    def _sample_gate_train_starts(self) -> np.ndarray:
        K = int(self.cfg.sweep_depth)
        L = int(self.cfg.seq_len)
        H = int(self.cfg.pred_len)
        max_start = len(self.base.train_raw_2d) - L - H
        starts = np.arange(K, max_start + 1, dtype=np.int64)
        rng = np.random.default_rng(int(self.cfg.seed))
        n = min(int(self.cfg.gate_train_windows), len(starts))
        if n < len(starts):
            starts = np.sort(rng.choice(starts, size=n, replace=False))
        return starts

    def train_gate(self):
        if self.channel_cal is None:
            raise RuntimeError("fit channel envelope first")
        gcfg = FIREv2GateConfig(
            init_beta=float(self.cfg.gate_init_beta),
            init_w_z=float(self.cfg.gate_init_w_z),
            init_w_a=float(self.cfg.gate_init_w_a),
            init_w_za=float(self.cfg.gate_init_w_za),
            gate_floor=float(self.cfg.gate_floor),
            gate_ceiling=1.0,
        )
        self.gate = MonotoneObservationGate(gcfg).to(self.device)
        opt = torch.optim.Adam(self.gate.parameters(), lr=float(self.cfg.gate_learning_rate))
        starts = self._sample_gate_train_starts()
        rng = np.random.default_rng(int(self.cfg.seed))
        L, H = int(self.cfg.seq_len), int(self.cfg.pred_len)
        bs = int(self.cfg.gate_batch_size)
        history = []

        print(f"[FIRE-v2] Learning gate on {len(starts)} chronological training windows...")
        for epoch in range(int(self.cfg.gate_epochs)):
            order = rng.permutation(starts)
            epoch_rows = []
            for s in tqdm(range(0, len(order), bs), desc=f"Gate {epoch+1}/{self.cfg.gate_epochs}", dynamic_ncols=True):
                idx = order[s:s + bs]
                histories = self._build_sweep_batch(self.base.train_raw_2d, idx)
                _, scores, contrast = self._raw_scores_for_histories(histories)

                opt.zero_grad(set_to_none=True)
                pred_final, _, gates, z_def = self._apply_gate_differentiable(histories, scores, contrast)
                target = np.stack([
                    self.base.train_raw_2d[int(i) + L:int(i) + L + H] for i in idx
                ], axis=0).astype(np.float32)
                target_t = torch.as_tensor(target, device=self.device)

                # Per-sample forecasting loss, robustly aggregated. This lowers sensitivity to
                # the sparse contaminated portion of the poisoned training chronology.
                per_sample_fc = F.smooth_l1_loss(pred_final, target_t, reduction="none").mean(dim=(1, 2))
                loss_fc = robust_trimmed_mean(per_sample_fc, float(self.cfg.gate_trim_fraction))

                g_all = torch.stack(gates, dim=1)  # [B,K,C]
                zdef_all = torch.stack(z_def, dim=1)

                # Soft envelope objective: large positive standardized defended revisions are
                # costly; no attack label or hard gate threshold is involved.
                env_per_sample = F.softplus(zdef_all).square().mean(dim=(1, 2))
                loss_env = robust_trimmed_mean(env_per_sample, float(self.cfg.gate_trim_fraction))

                # Minimal intervention: the gate must earn every deviation from 1.
                loss_fid = (1.0 - g_all).square().mean()

                loss = (
                    loss_fc
                    + float(self.cfg.lambda_envelope) * loss_env
                    + float(self.cfg.lambda_fidelity) * loss_fid
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.gate.parameters(), max_norm=5.0)
                opt.step()

                epoch_rows.append((
                    float(loss.detach().cpu()),
                    float(loss_fc.detach().cpu()),
                    float(loss_env.detach().cpu()),
                    float(loss_fid.detach().cpu()),
                    float(g_all.detach().mean().cpu()),
                    float(g_all.detach().min().cpu()),
                ))

            arr = np.asarray(epoch_rows, dtype=np.float64)
            rec = {
                "epoch": epoch + 1,
                "loss": float(arr[:, 0].mean()),
                "forecast_loss": float(arr[:, 1].mean()),
                "envelope_loss": float(arr[:, 2].mean()),
                "fidelity_loss": float(arr[:, 3].mean()),
                "gate_mean": float(arr[:, 4].mean()),
                "gate_min_batch_mean": float(arr[:, 5].mean()),
                "gate_parameters": self.gate.export(),
            }
            history.append(rec)
            print("[FIRE-v2][gate]", json.dumps(rec, indent=2))

        save_gate_checkpoint(self.gate_ckpt, self.gate, {"history": history, "base_commit": BASE_COMMIT})
        write_json(self.output_dir / "gate_training_history.json", history)
        write_json(self.output_dir / "gate_learned_parameters.json", self.gate.export())

    def load_gate(self):
        from fire_v2_core import load_gate_checkpoint
        self.gate, payload = load_gate_checkpoint(self.gate_ckpt, self.device)
        print("[FIRE-v2] Loaded gate:", json.dumps(self.gate.export(), indent=2))
        return payload

    @torch.no_grad()
    def evaluate_histories(self, current_histories: np.ndarray, indices: np.ndarray, tag: str):
        if self.gate is None or self.channel_cal is None:
            raise RuntimeError("gate/calibrator not ready")
        K = int(self.cfg.sweep_depth)
        usable = indices >= K
        histories_now = current_histories[usable]
        idx_u = indices[usable]
        raw_out, def_out, all_z, all_a, all_g, all_zdef = [], [], [], [], [], []
        bs = int(self.cfg.eval_sweep_batch_size)

        for s in tqdm(range(0, len(idx_u), bs), desc=f"FIRE-v2 eval [{tag}]", dynamic_ncols=True):
            e = min(len(idx_u), s + bs)
            sweeps = []
            for hcur, idx in zip(histories_now[s:e], idx_u[s:e]):
                hs, _ = build_backward_origin_histories(hcur, self.base.test_raw_2d, int(idx), K)
                sweeps.append(np.stack(hs, axis=0))
            sweeps = np.stack(sweeps, axis=0).astype(np.float32)
            raw_preds, scores, contrast = self._raw_scores_for_histories(sweeps)
            pred_def, _, gates, z_def = self._apply_gate_differentiable(sweeps, scores, contrast)

            raw_out.append(raw_preds[:, -1])
            def_out.append(pred_def.detach().cpu().numpy())
            all_z.append(scores["excess_z"])
            all_a.append(contrast)
            all_g.append(torch.stack(gates, dim=1).cpu().numpy())
            all_zdef.append(torch.stack(z_def, dim=1).cpu().numpy())

        ret = {
            "indices": idx_u,
            "raw_forecast": np.concatenate(raw_out, axis=0).astype(np.float32),
            "defended_forecast": np.concatenate(def_out, axis=0).astype(np.float32),
            "excess_z": np.concatenate(all_z, axis=0).astype(np.float32),
            "origin_contrast": np.concatenate(all_a, axis=0).astype(np.float32),
            "gate": np.concatenate(all_g, axis=0).astype(np.float32),
            "defended_envelope_z": np.concatenate(all_zdef, axis=0).astype(np.float32),
        }
        np.savez_compressed(self.output_dir / f"fire_v2_diagnostics_{tag}.npz", **ret)
        return ret, usable

    def run(self, reuse_gate: bool = False):
        self.ensure_artifacts()
        self.fit_channel_envelope()
        if reuse_gate and self.gate_ckpt.exists():
            self.load_gate()
        else:
            self.train_gate()
        self.gate.eval()

        attack_dict = self.base.attack_dict
        feat = attack_dict["features"].detach().cpu().numpy()
        if feat.ndim == 4:
            feat = feat[:, :, 0, :]
        attacked_hist = np.transpose(feat, (0, 2, 1)).astype(np.float32)
        indices = attack_dict["indices"].detach().cpu().numpy().astype(np.int64)
        clean_hist = np.stack([
            self.base.test_raw_2d[i:i + int(self.cfg.seq_len)] for i in indices
        ], axis=0).astype(np.float32)

        attack_res, usable = self.evaluate_histories(attacked_hist, indices, "attack")
        clean_res, usable_c = self.evaluate_histories(clean_hist, indices, "clean")
        if not np.array_equal(usable, usable_c):
            raise RuntimeError("Attack/clean usable masks differ")

        clean_targets = attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:
            clean_targets = np.transpose(clean_targets, (0, 2, 1)).astype(np.float32)
        clean_targets = clean_targets[usable]

        attack_targets = attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0, 2, 1)).astype(np.float32)
        attack_targets = attack_targets[usable]

        # Attack metadata starts here: evaluation only, never scoring/gating/training.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = int(attack_dict["pattern_len"].item())
        pl = min(pattern_len, int(self.cfg.pred_len))

        raw_clean_mae = float(mean_absolute_error(clean_targets.reshape(-1), clean_res["raw_forecast"].reshape(-1)))
        def_clean_mae = float(mean_absolute_error(clean_targets.reshape(-1), clean_res["defended_forecast"].reshape(-1)))
        raw_attack_mae = float(mean_absolute_error(
            attack_targets[:, :pl, :][:, :, atk_vars].reshape(-1),
            attack_res["raw_forecast"][:, :pl, :][:, :, atk_vars].reshape(-1),
        ))
        def_attack_mae = float(mean_absolute_error(
            attack_targets[:, :pl, :][:, :, atk_vars].reshape(-1),
            attack_res["defended_forecast"][:, :pl, :][:, :, atk_vars].reshape(-1),
        ))

        non_mask = np.ones(attack_res["raw_forecast"].shape[-1], dtype=bool)
        non_mask[atk_vars] = False
        raw_nonattack = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1), attack_res["raw_forecast"][:, :, non_mask].reshape(-1)
        ))
        def_nonattack = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1), attack_res["defended_forecast"][:, :, non_mask].reshape(-1)
        ))

        max_z_a = np.max(attack_res["excess_z"], axis=1)
        max_z_c = np.max(clean_res["excess_z"], axis=1)
        min_g_a = np.min(attack_res["gate"], axis=1)
        min_g_c = np.min(clean_res["gate"], axis=1)

        summary = {
            "base_timestridefense_commit": BASE_COMMIT,
            "raw_clean_mae": raw_clean_mae,
            "defended_clean_mae": def_clean_mae,
            "clean_mae_delta": def_clean_mae - raw_clean_mae,
            "raw_attack_mae": raw_attack_mae,
            "defended_attack_mae": def_attack_mae,
            "attack_mae_gain": def_attack_mae - raw_attack_mae,
            "raw_nonattacked_mae_on_triggered_inputs": raw_nonattack,
            "defended_nonattacked_mae_on_triggered_inputs": def_nonattack,
            "nonattacked_mae_delta": def_nonattack - raw_nonattack,
            "gate_parameters": self.gate.export(),
            "attack_gate_distribution": gate_distribution(attack_res["gate"]),
            "clean_gate_distribution": gate_distribution(clean_res["gate"]),
            "attack_min_gate_per_channel": dist(min_g_a),
            "clean_min_gate_per_channel": dist(min_g_c),
            "attack_max_z": dist(max_z_a),
            "clean_max_z": dist(max_z_c),
        }

        # Oracle diagnostics only. They do not influence predictions.
        try:
            y = np.concatenate([np.zeros(max_z_c.size), np.ones(max_z_a.size)])
            sc = np.concatenate([max_z_c.reshape(-1), max_z_a.reshape(-1)])
            summary["oracle_channel_coordinate_attack_vs_clean_auroc"] = float(roc_auc_score(y, sc))
            summary["oracle_channel_coordinate_attack_vs_clean_auprc"] = float(average_precision_score(y, sc))
        except Exception as exc:
            summary["oracle_metric_error"] = repr(exc)

        write_json(self.output_dir / "final_results.json", summary)
        print("\n[FIRE-v2] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    out = Path(args.output_dir or cfg.output_dir)
    print("[FIRE-v2] device:", device)
    print("[FIRE-v2] output:", out)
    FIREv2Runner(cfg, device, out).run(reuse_gate=args.reuse_gate)


if __name__ == "__main__":
    main()
