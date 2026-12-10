#!/usr/bin/env python3
"""FIRE-v3: Channel-wise Maximum Safe Observation Acceptance for TimeGuard/BackTime.

This script is a full inference-time defense built on the existing Timestridefense FIRE
stack. It reuses the completed BackTime artifacts and poisoned victim checkpoint when
present. FIRE-v3 itself does not retrain the BackTime attacker and does not use attack
metadata for calibration, scoring, safe-region construction, or intervention.

Expected files copied into the TimeGuard repository root:
  defense_fire.py
  fire_channel_diag.py
  fire_v3_core.py
  defense_fire_v3.py

Run:
  python defense_fire_v3.py --defense_config_path configs/fire_v3/FIRE_V3.yaml
"""
from __future__ import annotations

import argparse
import json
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
from fire_v3_core import (
    EPS,
    FIREv3SafetyConfig,
    TorchChannelEnvelope,
    calibrate_safe_thresholds,
    causal_origin_contrast,
    distribution_summary,
    effective_thresholds,
    save_safety_calibration,
)

BASE_COMMIT = "7d16bd3cc06fc64bd1c845307b3fad2bff5ca1a2"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--defense_config_path", required=True)
    p.add_argument("--output_dir", default=None)
    return p.parse_args()


def load_cfg(path: str):
    default = yaml.load(open("configs/default_config.yaml", "r"), Loader=yaml.FullLoader)
    raw = yaml.load(open(path, "r"), Loader=yaml.FullLoader)
    cfg = raw["FIRE_V3"]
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


class FIREv3Runner:
    def __init__(self, cfg, device: torch.device, output_dir: Path):
        self.cfg = cfg
        self.device = device
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.base = TimeGuardFIRE(cfg, device)
        self.channel_cal: ChannelFIRECalibrator | None = None
        self.torch_env: TorchChannelEnvelope | None = None
        self.abs_threshold: np.ndarray | None = None
        self.jump_threshold: np.ndarray | None = None
        self.train_transition_z: np.ndarray | None = None
        self.safety_cfg = FIREv3SafetyConfig(
            abs_quantile=float(cfg.safe_abs_quantile),
            jump_quantile=float(cfg.safe_jump_quantile),
            solver_steps=int(cfg.solver_steps),
            solver_lr=float(cfg.solver_lr),
            safety_penalty=float(cfg.safety_penalty),
            violation_tolerance=float(cfg.violation_tolerance),
            min_solver_steps=int(cfg.min_solver_steps),
        )

    def ensure_artifacts(self):
        # TimeGuardFIRE.__init__ already checks poisoned_dataset.csv and test_attacked_data.pth.
        # The victim checkpoint is reused when available. If it is missing, only the ordinary
        # poisoned victim is trained; the BackTime attacker is NOT rerun.
        self.base.train_or_load_victim()
        self.base.model.eval()
        for p in self.base.model.parameters():
            p.requires_grad_(False)

    def _save_channel_calibration(self, summary: Dict[str, float]):
        assert self.channel_cal is not None
        self.channel_cal.save(self.output_dir)
        with open(self.output_dir / "channel_calibration_summary.json", "w") as f:
            json.dump(summary, f, indent=2)

    def fit_calibration(self):
        print("[FIRE-v3] Collecting chronological training transitions...")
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
        cal_summary = cal.fit(innov, rev)
        scores = cal.score_arrays(innov, rev)
        z = scores["excess_z"].astype(np.float32)
        safe = calibrate_safe_thresholds(
            z,
            sweep_depth=int(self.cfg.sweep_depth),
            abs_quantile=float(self.cfg.safe_abs_quantile),
            jump_quantile=float(self.cfg.safe_jump_quantile),
        )

        self.channel_cal = cal
        self.torch_env = TorchChannelEnvelope.from_calibrator(cal).to(self.device)
        self.torch_env.eval()
        self.abs_threshold = safe["abs_threshold"]
        self.jump_threshold = safe["jump_threshold"]
        self.train_transition_z = z

        self._save_channel_calibration(cal_summary)
        save_safety_calibration(
            self.output_dir / "fire_v3_safety_calibration.npz",
            self.safety_cfg,
            {
                "abs_threshold": self.abs_threshold,
                "jump_threshold": self.jump_threshold,
            },
        )
        with open(self.output_dir / "fire_v3_calibration_summary.json", "w") as f:
            json.dump({
                "base_commit": BASE_COMMIT,
                "n_transitions": int(len(z)),
                "num_channels": int(z.shape[1]),
                "abs_quantile": float(self.cfg.safe_abs_quantile),
                "jump_quantile": float(self.cfg.safe_jump_quantile),
                "abs_threshold": distribution_summary(self.abs_threshold),
                "jump_threshold": distribution_summary(self.jump_threshold),
                "channel_calibration": cal_summary,
            }, f, indent=2)
        print("[FIRE-v3][calibration]", json.dumps({
            "abs_threshold": distribution_summary(self.abs_threshold),
            "jump_threshold": distribution_summary(self.jump_threshold),
        }, indent=2))

    @torch.no_grad()
    def _raw_scores_for_histories(self, histories: np.ndarray):
        """Forecast all raw origins and return channel FIRE arrays.

        histories: [B,K+1,L,C]
        """
        assert self.channel_cal is not None
        B, KP1, L, C = histories.shape
        H = int(self.cfg.pred_len)
        flat = histories.reshape(B * KP1, L, C)
        preds = self.base.forecast_histories_batch(flat).reshape(B, KP1, H, C)
        innov = histories[:, 1:, -1, :] - preds[:, :-1, 0, :]
        rev = preds[:, 1:, :-1, :] - preds[:, :-1, 1:, :]
        d = self.channel_cal.score_arrays(
            innov.reshape(-1, C), rev.reshape(-1, H - 1, C)
        )
        scores = {k: v.reshape(B, KP1 - 1, C) for k, v in d.items()}
        contrast = causal_origin_contrast(scores["excess_z"])
        eff = effective_thresholds(
            scores["excess_z"], self.abs_threshold, self.jump_threshold
        )
        return preds.astype(np.float32), scores, contrast.astype(np.float32), eff.astype(np.float32)

    def _dynamic_z(
        self,
        accepted_new: torch.Tensor,
        anchor_new: torch.Tensor,
        pred_cur: torch.Tensor,
        pred_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute defended I, R, z with the envelope queried at defended innovation."""
        assert self.channel_cal is not None and self.torch_env is not None
        innov_scale = torch.as_tensor(
            self.channel_cal.innovation_scale, device=self.device, dtype=torch.float32
        )
        rev_scale = torch.as_tensor(
            self.channel_cal.revision_scale, device=self.device, dtype=torch.float32
        )
        I = torch.abs(accepted_new - anchor_new) / (innov_scale[None, :] + EPS)
        rev = pred_cur[:, :-1, :] - pred_prev[:, 1:, :]
        r_std = rev / (rev_scale[None, :, :] + EPS)
        R = torch.sqrt(torch.mean(r_std.square(), dim=1) + EPS)
        med, scale = self.torch_env(I)
        z = (R - med) / (scale + EPS)
        return I, R, z

    def _solve_one_origin(
        self,
        h: torch.Tensor,
        pred_prev: torch.Tensor,
        raw_new_np: np.ndarray,
        raw_scores_j: Dict[str, np.ndarray],
        eff_threshold_np: np.ndarray,
    ):
        """Solve channel-wise maximum safe observation acceptance for one origin.

        The decision variables are g in [0,1]^C. Only channels whose *raw* update violates
        the calibrated safe region are allowed to move away from 1. The objective is the
        smallest intervention that removes defended envelope violations.
        """
        B, _, C = h.shape
        raw_new = torch.as_tensor(raw_new_np, device=self.device, dtype=torch.float32)
        eff_thr = torch.as_tensor(eff_threshold_np, device=self.device, dtype=torch.float32)
        raw_z = torch.as_tensor(raw_scores_j["excess_z"], device=self.device, dtype=torch.float32)
        suspicious = raw_z > eff_thr
        mask = suspicious.float()

        anchor_new = pred_prev[:, 0, :].detach()
        raw_delta = raw_new - anchor_new

        # Closed-form proportional safe-ratio is used only as a warm start. The final gate
        # is refined through the frozen nonlinear forecaster and defended envelope.
        raw_R = torch.as_tensor(raw_scores_j["revision_mag"], device=self.device, dtype=torch.float32)
        raw_med = torch.as_tensor(raw_scores_j["expected_revision_median"], device=self.device, dtype=torch.float32)
        raw_scale = torch.as_tensor(raw_scores_j["expected_revision_scale"], device=self.device, dtype=torch.float32)
        cap_R = (raw_med + eff_thr * raw_scale).clamp_min(0.0)
        g0 = torch.minimum(torch.ones_like(raw_R), cap_R / (raw_R + EPS))
        g0 = torch.where(suspicious, g0.clamp(0.0, 1.0), torch.ones_like(g0))

        if not bool(torch.any(suspicious)):
            accepted = raw_new
            h_new = torch.cat([h[:, 1:, :], accepted[:, None, :]], dim=1)
            with torch.no_grad():
                pred_cur = self.base._forward_tensor(h_new)
                _, _, zdef = self._dynamic_z(accepted, anchor_new, pred_cur, pred_prev)
            return h_new.detach(), pred_cur.detach(), g0.detach(), zdef.detach(), 0, suspicious.detach()

        gvar = torch.nn.Parameter(g0.clone())
        opt = torch.optim.Adam([gvar], lr=float(self.safety_cfg.solver_lr))
        last_max_violation = float("inf")
        steps_used = 0

        for it in range(int(self.safety_cfg.solver_steps)):
            opt.zero_grad(set_to_none=True)
            # Non-suspicious channels are fixed to full acceptance.
            g = torch.where(suspicious, gvar.clamp(0.0, 1.0), torch.ones_like(gvar))
            accepted = anchor_new + g * raw_delta
            h_cand = torch.cat([h[:, 1:, :], accepted[:, None, :]], dim=1)
            pred_cur = self.base._forward_tensor(h_cand)
            _, _, zdef = self._dynamic_z(accepted, anchor_new, pred_cur, pred_prev)
            violation = F.relu(zdef - eff_thr)

            denom = mask.sum().clamp_min(1.0)
            accept_loss = (((1.0 - g).square()) * mask).sum() / denom
            # Safety is evaluated on every output channel because changing one suspicious
            # input channel can influence another channel through the multivariate model.
            safety_loss = violation.square().mean()
            loss = accept_loss + float(self.safety_cfg.safety_penalty) * safety_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_([gvar], max_norm=10.0)
            opt.step()
            with torch.no_grad():
                gvar.clamp_(0.0, 1.0)
                gvar[~suspicious] = 1.0
                maxv = float(violation.max().detach().cpu()) if violation.numel() else 0.0
            steps_used = it + 1
            last_max_violation = maxv
            if (
                steps_used >= int(self.safety_cfg.min_solver_steps)
                and maxv <= float(self.safety_cfg.violation_tolerance)
            ):
                break

        with torch.no_grad():
            g = torch.where(suspicious, gvar.clamp(0.0, 1.0), torch.ones_like(gvar))
            accepted = anchor_new + g * raw_delta
            h_new = torch.cat([h[:, 1:, :], accepted[:, None, :]], dim=1)
            pred_cur = self.base._forward_tensor(h_new)
            _, _, zdef = self._dynamic_z(accepted, anchor_new, pred_cur, pred_prev)
        return h_new.detach(), pred_cur.detach(), g.detach(), zdef.detach(), steps_used, suspicious.detach()

    def defend_sweep(self, histories: np.ndarray, scores: Dict[str, np.ndarray], eff: np.ndarray):
        """Run constrained channel-wise acceptance from earliest to latest origin."""
        B, KP1, _, C = histories.shape
        h = torch.as_tensor(histories[:, 0], device=self.device, dtype=torch.float32)
        with torch.no_grad():
            pred_prev = self.base._forward_tensor(h)

        gates, zdefs, suspects, step_counts = [], [], [], []
        for j in range(KP1 - 1):
            raw_scores_j = {k: v[:, j, :] for k, v in scores.items()}
            h, pred_prev, g, zdef, nstep, sus = self._solve_one_origin(
                h,
                pred_prev,
                histories[:, j + 1, -1, :],
                raw_scores_j,
                eff[:, j, :],
            )
            gates.append(g.cpu().numpy().astype(np.float32))
            zdefs.append(zdef.cpu().numpy().astype(np.float32))
            suspects.append(sus.cpu().numpy().astype(np.uint8))
            step_counts.append(np.full((B,), nstep, dtype=np.int16))

        return (
            pred_prev.cpu().numpy().astype(np.float32),
            np.stack(gates, axis=1),
            np.stack(zdefs, axis=1),
            np.stack(suspects, axis=1),
            np.stack(step_counts, axis=1),
        )

    def evaluate_histories(self, current_histories: np.ndarray, indices: np.ndarray, tag: str):
        K = int(self.cfg.sweep_depth)
        usable = indices >= K
        histories_now = current_histories[usable]
        idx_u = indices[usable]
        raw_out, def_out = [], []
        all_z, all_a, all_eff, all_g, all_zdef, all_sus, all_steps = [], [], [], [], [], [], []
        bs = int(self.cfg.sweep_batch_size)

        for s in tqdm(range(0, len(idx_u), bs), desc=f"FIRE-v3 eval [{tag}]", dynamic_ncols=True):
            e = min(len(idx_u), s + bs)
            sweeps = []
            for hcur, idx in zip(histories_now[s:e], idx_u[s:e]):
                hs, _ = build_backward_origin_histories(hcur, self.base.test_raw_2d, int(idx), K)
                sweeps.append(np.stack(hs, axis=0))
            sweeps = np.stack(sweeps, axis=0).astype(np.float32)

            raw_preds, scores, contrast, eff = self._raw_scores_for_histories(sweeps)
            defended, gates, zdef, sus, steps = self.defend_sweep(sweeps, scores, eff)

            raw_out.append(raw_preds[:, -1])
            def_out.append(defended)
            all_z.append(scores["excess_z"])
            all_a.append(contrast)
            all_eff.append(eff)
            all_g.append(gates)
            all_zdef.append(zdef)
            all_sus.append(sus)
            all_steps.append(steps)

        ret = {
            "indices": idx_u,
            "raw_forecast": np.concatenate(raw_out, axis=0).astype(np.float32),
            "defended_forecast": np.concatenate(def_out, axis=0).astype(np.float32),
            "excess_z": np.concatenate(all_z, axis=0).astype(np.float32),
            "origin_contrast": np.concatenate(all_a, axis=0).astype(np.float32),
            "effective_threshold": np.concatenate(all_eff, axis=0).astype(np.float32),
            "acceptance": np.concatenate(all_g, axis=0).astype(np.float32),
            "defended_envelope_z": np.concatenate(all_zdef, axis=0).astype(np.float32),
            "suspicious_mask": np.concatenate(all_sus, axis=0).astype(np.uint8),
            "solver_steps": np.concatenate(all_steps, axis=0).astype(np.int16),
        }
        np.savez_compressed(self.output_dir / f"fire_v3_diagnostics_{tag}.npz", **ret)
        return ret, usable

    @staticmethod
    def _acceptance_summary(g: np.ndarray) -> Dict[str, float]:
        d = distribution_summary(g)
        x = np.asarray(g)
        d.update({
            "frac_lt_0.99": float(np.mean(x < 0.99)),
            "frac_lt_0.95": float(np.mean(x < 0.95)),
            "frac_lt_0.75": float(np.mean(x < 0.75)),
            "frac_lt_0.50": float(np.mean(x < 0.50)),
            "frac_lt_0.25": float(np.mean(x < 0.25)),
        })
        return d

    def run(self):
        self.ensure_artifacts()
        self.fit_calibration()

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
            raise RuntimeError("attack/clean usable masks differ")

        clean_targets = attack_dict["clean_targets"].detach().cpu().numpy()
        if clean_targets.ndim == 3:
            clean_targets = np.transpose(clean_targets, (0, 2, 1)).astype(np.float32)
        clean_targets = clean_targets[usable]

        attack_targets = attack_dict["targets"].detach().cpu().numpy()
        if attack_targets.ndim == 3:
            attack_targets = np.transpose(attack_targets, (0, 2, 1)).astype(np.float32)
        attack_targets = attack_targets[usable]

        # Evaluation-only metadata begins here. It is never used above.
        atk_vars = attack_dict["atk_vars"].detach().cpu().numpy().astype(np.int64)
        pattern_len = int(attack_dict["pattern_len"].item())
        pl = min(pattern_len, int(self.cfg.pred_len))

        raw_clean_mae = float(mean_absolute_error(
            clean_targets.reshape(-1), clean_res["raw_forecast"].reshape(-1)
        ))
        def_clean_mae = float(mean_absolute_error(
            clean_targets.reshape(-1), clean_res["defended_forecast"].reshape(-1)
        ))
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
            clean_targets[:, :, non_mask].reshape(-1),
            attack_res["raw_forecast"][:, :, non_mask].reshape(-1),
        ))
        def_nonattack = float(mean_absolute_error(
            clean_targets[:, :, non_mask].reshape(-1),
            attack_res["defended_forecast"][:, :, non_mask].reshape(-1),
        ))

        g_a = attack_res["acceptance"]
        g_c = clean_res["acceptance"]
        sus_a = attack_res["suspicious_mask"].astype(bool)
        sus_c = clean_res["suspicious_mask"].astype(bool)
        viol_a_before = np.maximum(attack_res["excess_z"] - attack_res["effective_threshold"], 0.0)
        viol_c_before = np.maximum(clean_res["excess_z"] - clean_res["effective_threshold"], 0.0)
        viol_a_after = np.maximum(attack_res["defended_envelope_z"] - attack_res["effective_threshold"], 0.0)
        viol_c_after = np.maximum(clean_res["defended_envelope_z"] - clean_res["effective_threshold"], 0.0)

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
            "attack_acceptance": self._acceptance_summary(g_a),
            "clean_acceptance": self._acceptance_summary(g_c),
            "attack_suspicious_coordinate_rate": float(np.mean(sus_a)),
            "clean_suspicious_coordinate_rate": float(np.mean(sus_c)),
            "attack_violation_before": distribution_summary(viol_a_before[sus_a] if np.any(sus_a) else np.array([])),
            "attack_violation_after": distribution_summary(viol_a_after[sus_a] if np.any(sus_a) else np.array([])),
            "clean_violation_before": distribution_summary(viol_c_before[sus_c] if np.any(sus_c) else np.array([])),
            "clean_violation_after": distribution_summary(viol_c_after[sus_c] if np.any(sus_c) else np.array([])),
            "attack_solver_steps": distribution_summary(attack_res["solver_steps"]),
            "clean_solver_steps": distribution_summary(clean_res["solver_steps"]),
            "safety": {
                "abs_quantile": float(self.cfg.safe_abs_quantile),
                "jump_quantile": float(self.cfg.safe_jump_quantile),
                "solver_steps": int(self.cfg.solver_steps),
                "solver_lr": float(self.cfg.solver_lr),
                "safety_penalty": float(self.cfg.safety_penalty),
                "violation_tolerance": float(self.cfg.violation_tolerance),
            },
        }

        # Oracle diagnostic only, after all defended predictions are complete.
        try:
            attack_score = np.max(
                attack_res["excess_z"] - attack_res["effective_threshold"], axis=(1, 2)
            )
            clean_score = np.max(
                clean_res["excess_z"] - clean_res["effective_threshold"], axis=(1, 2)
            )
            y = np.concatenate([np.zeros(len(clean_score)), np.ones(len(attack_score))])
            sc = np.concatenate([clean_score, attack_score])
            summary["oracle_attack_vs_clean_safe_violation_auroc"] = float(roc_auc_score(y, sc))
            summary["oracle_attack_vs_clean_safe_violation_auprc"] = float(average_precision_score(y, sc))
        except Exception as exc:
            summary["oracle_metric_error"] = repr(exc)

        with open(self.output_dir / "final_results.json", "w") as f:
            json.dump(summary, f, indent=2)
        print("\n[FIRE-v3] FINAL RESULTS\n" + json.dumps(summary, indent=2))
        return summary


def main():
    args = parse_args()
    cfg = load_cfg(args.defense_config_path)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    seed_torch(int(cfg.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.Model.device = device
    print("[FIRE-v3] device:", device)
    FIREv3Runner(cfg, device, Path(cfg.output_dir)).run()


if __name__ == "__main__":
    main()
