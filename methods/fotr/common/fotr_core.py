from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import json

import numpy as np
import torch

EPS = 1e-8


def _mad(x: np.ndarray, axis=0) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis)


def robust_scale(x: np.ndarray, axis=0, floor: np.ndarray | float | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    s = 1.4826 * _mad(x, axis=axis)
    if floor is None:
        ref = np.median(np.abs(x), axis=axis)
        floor = np.maximum(ref * 1e-3, 1e-4)
    return np.maximum(s, floor).astype(np.float32)


def distribution_summary(x: np.ndarray) -> Dict[str, float]:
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


@dataclass
class FOTRConfig:
    """Forecast-Origin Takeover Reconciliation configuration.

    `calibration_fpr` is the only statistical selectivity parameter.  The group
    penalty is calibrated per channel from the null group-gradient distribution.
    The remaining solver values control numerical accuracy only.
    """

    sweep_depth: int = 6
    calibration_fpr: float = 0.01
    solver_iters: int = 40
    solver_tol: float = 1e-4
    scale_floor_ratio: float = 0.05


def build_backward_origin_histories(
    current_history: np.ndarray,
    raw_series: np.ndarray,
    current_start_idx: int,
    sweep_depth: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Construct legal earlier forecast origins without attack metadata.

    The current history covers [idx, idx+L).  Moving k origins backward prefixes
    the k observations that were already available at that earlier time and drops
    the k newest points from the current history.  Any manipulated values that are
    still inside the truncated current history remain manipulated naturally.
    """
    cur = np.asarray(current_history, dtype=np.float32)
    raw = np.asarray(raw_series, dtype=np.float32)
    L = cur.shape[0]
    max_k = min(int(sweep_depth), int(current_start_idx), L - 1)
    histories: List[np.ndarray] = []
    starts: List[int] = []
    for k in range(max_k, -1, -1):
        if k == 0:
            h = cur.copy()
        else:
            prefix = raw[current_start_idx - k: current_start_idx]
            h = np.concatenate([prefix, cur[: L - k]], axis=0)
        if h.shape != cur.shape:
            raise RuntimeError(f"bad sweep history shape {h.shape}; expected {cur.shape}")
        histories.append(h.astype(np.float32, copy=False))
        starts.append(int(current_start_idx - k))
    return histories, starts


def build_chronological_forecast_stacks(
    predictions: np.ndarray,
    current_indices: np.ndarray,
    sweep_depth: int,
) -> np.ndarray:
    """Gather [B,O,H,C] chronological origin forecasts from an ordered prediction bank."""
    p = np.asarray(predictions, dtype=np.float32)
    idx = np.asarray(current_indices, dtype=np.int64)
    K = int(sweep_depth)
    if p.ndim != 3:
        raise ValueError("predictions must be [N,H,C]")
    if np.any(idx < K) or np.any(idx >= len(p)):
        raise ValueError("current_indices out of range for requested sweep_depth")
    return np.stack([p[idx - K + j] for j in range(K + 1)], axis=1).astype(np.float32)


def origin_lattice_numpy(forecasts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align all origins onto the current origin's absolute future horizon.

    forecasts: [B,O,H,C], ordered earliest -> current.

    Returns
    -------
    lattice: [B,O,H,C]
        lattice[:,j,q] is origin j's prediction for the absolute time represented
        by current-origin horizon q. Invalid cells are zero.
    mask: [O,H]
        1 when that origin actually forecast the absolute future position.
    """
    f = np.asarray(forecasts, dtype=np.float32)
    if f.ndim != 4:
        raise ValueError("forecasts must be [B,O,H,C]")
    B, O, H, C = f.shape
    K = O - 1
    out = np.zeros_like(f, dtype=np.float32)
    mask = np.zeros((O, H), dtype=np.float32)
    for j in range(O):
        offset = K - j
        n = H - offset
        if n <= 0:
            continue
        out[:, j, :n, :] = f[:, j, offset:offset + n, :]
        mask[j, :n] = 1.0
    return out, mask


def origin_lattice_torch(forecasts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    if forecasts.ndim != 4:
        raise ValueError("forecasts must be [B,O,H,C]")
    B, O, H, C = forecasts.shape
    K = O - 1
    out = torch.zeros_like(forecasts)
    mask = torch.zeros((O, H), device=forecasts.device, dtype=forecasts.dtype)
    for j in range(O):
        offset = K - j
        n = H - offset
        if n <= 0:
            continue
        out[:, j, :n, :] = forecasts[:, j, offset:offset + n, :]
        mask[j, :n] = 1.0
    return out, mask


def _scale_from_calibration_stacks(stacks: np.ndarray, floor_ratio: float) -> np.ndarray:
    """Robust normal cross-origin disagreement scale [H,C]."""
    f = np.asarray(stacks, dtype=np.float32)
    B, O, H, C = f.shape
    K = O - 1
    scales = np.zeros((H, C), dtype=np.float32)
    valid_q = []
    for q in range(H):
        vals = []
        for j in range(O):
            h = K - j + q
            if 0 <= h < H:
                vals.append(f[:, j, h, :])
        v = np.stack(vals, axis=1)  # [B,n_origin,C]
        if v.shape[1] >= 2:
            center = np.median(v, axis=1, keepdims=True)
            residual = (v - center).reshape(-1, C)
            # floor relative to the channel's typical forecast magnitude at this q.
            ref = np.median(np.abs(v.reshape(-1, C)), axis=0)
            floor = np.maximum(ref * float(floor_ratio) * 1e-2, 1e-4)
            scales[q] = robust_scale(residual, axis=0, floor=floor)
            valid_q.append(q)
    if not valid_q:
        raise RuntimeError("no future position has at least two overlapping origins")
    # Positions seen by only the current origin cannot identify takeover; their scale is
    # numerically irrelevant because the group gradient is zero.  Use the nearest valid
    # scale to keep all tensor operations well-defined.
    for q in range(H):
        if np.all(scales[q] == 0):
            nearest = min(valid_q, key=lambda z: abs(z - q))
            scales[q] = scales[nearest]
    return np.maximum(scales, 1e-4).astype(np.float32)


def null_group_scores(stacks: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """KKT group-gradient norms for the zero-takeover model.

    For the convex objective used by FOTR, zero takeover is optimal for a group when
    its gradient norm does not exceed the group penalty.  These scores therefore give
    a direct, model-matched calibration statistic for lambda.

    Returns [B,O-1,C].
    """
    lattice, mask = origin_lattice_numpy(stacks)
    z = lattice / scale[None, None, :, :]
    m = mask[None, :, :, None]
    count = np.maximum(mask.sum(axis=0), 1.0)[None, :, None]
    y0 = (z * m).sum(axis=1) / count  # [B,H,C]
    residual = (y0[:, None, :, :] - z) * m
    grad = np.flip(np.cumsum(np.flip(residual, axis=1), axis=1), axis=1)
    # A_0 is not an identifiable change because it is absorbed by the shared future.
    grad = grad[:, 1:, :, :]
    return np.sqrt(np.sum(np.square(grad), axis=2) + EPS).astype(np.float32)


class FOTRCalibrator:
    def __init__(self, cfg: FOTRConfig):
        self.cfg = cfg
        self.scale: np.ndarray | None = None  # [H,C]
        self.lambda_channel: np.ndarray | None = None  # [C]

    def fit(self, forecast_stacks: np.ndarray) -> Dict[str, object]:
        s = np.asarray(forecast_stacks, dtype=np.float32)
        if s.ndim != 4:
            raise ValueError("forecast_stacks must be [B,O,H,C]")
        if s.shape[1] != int(self.cfg.sweep_depth) + 1:
            raise ValueError("forecast_stacks origin count does not match sweep_depth")
        self.scale = _scale_from_calibration_stacks(s, float(self.cfg.scale_floor_ratio))
        scores = null_group_scores(s, self.scale)
        q = 1.0 - float(self.cfg.calibration_fpr)
        # Per-channel calibration prevents naturally volatile channels from being
        # systematically over-corrected.  Poison contamination is sparse in time, while
        # the empirical high quantile is estimated from all chronological windows.
        self.lambda_channel = np.quantile(scores.reshape(-1, scores.shape[-1]), q, axis=0).astype(np.float32)
        self.lambda_channel = np.maximum(self.lambda_channel, 1e-4).astype(np.float32)
        return {
            "n_calibration_stacks": int(len(s)),
            "num_origins": int(s.shape[1]),
            "pred_len": int(s.shape[2]),
            "num_channels": int(s.shape[3]),
            "calibration_fpr": float(self.cfg.calibration_fpr),
            "scale": distribution_summary(self.scale),
            "lambda_channel": distribution_summary(self.lambda_channel),
            "null_group_score": distribution_summary(scores),
        }

    def save(self, output_dir: str | Path, summary: Dict[str, object] | None = None) -> None:
        if self.scale is None or self.lambda_channel is None:
            raise RuntimeError("fit calibrator first")
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p / "fotr_calibration.npz",
            scale=self.scale,
            lambda_channel=self.lambda_channel,
        )
        with open(p / "fotr_calibration.json", "w") as f:
            json.dump({
                "config": asdict(self.cfg),
                "summary": summary or {},
            }, f, indent=2)

    @classmethod
    def load(cls, output_dir: str | Path) -> "FOTRCalibrator":
        p = Path(output_dir)
        with open(p / "fotr_calibration.json", "r") as f:
            meta = json.load(f)
        obj = cls(FOTRConfig(**meta["config"]))
        a = np.load(p / "fotr_calibration.npz")
        obj.scale = a["scale"].astype(np.float32)
        obj.lambda_channel = a["lambda_channel"].astype(np.float32)
        return obj


def _cumulative_operator_lipschitz(num_origins: int) -> float:
    """Spectral-norm squared of the change-increment cumulative operator."""
    O = int(num_origins)
    if O <= 1:
        return 1.0
    # columns correspond to A_1..A_{O-1}; row j contains increments r<=j.
    T = np.zeros((O, O - 1), dtype=np.float64)
    for j in range(O):
        for r in range(1, O):
            if j >= r:
                T[j, r - 1] = 1.0
    return max(float(np.linalg.norm(T, 2) ** 2), 1.0)


@torch.no_grad()
def solve_takeover_torch(
    forecasts: torch.Tensor,
    scale: torch.Tensor,
    lambda_channel: torch.Tensor,
    solver_iters: int = 40,
    solver_tol: float = 1e-4,
) -> Dict[str, torch.Tensor | int | float]:
    """Convex forecast-origin takeover decomposition.

    In standardized coordinates, FOTR solves

        min_{Y,A} 1/2 || M * (Z - Y - cumsum(A)) ||_F^2
                  + sum_c lambda_c sum_{r>=1} ||A_{r,:,c}||_2.

    Y is the shared future, while A contains sparse origin-wise pattern increments.
    The cumulative takeover D=cumsum(A) is subtracted from the current forecast.
    Proximal gradient has a closed-form group-shrink step; there is no model
    backpropagation, attack label, gate, or learned repair network.
    """
    if forecasts.ndim != 4:
        raise ValueError("forecasts must be [B,O,H,C]")
    B, O, H, C = forecasts.shape
    if O < 2:
        raise ValueError("need at least two forecast origins")
    if tuple(scale.shape) != (H, C):
        raise ValueError(f"scale must be {(H,C)}, got {tuple(scale.shape)}")
    if tuple(lambda_channel.shape) != (C,):
        raise ValueError(f"lambda_channel must be {(C,)}, got {tuple(lambda_channel.shape)}")

    lattice, mask2 = origin_lattice_torch(forecasts)
    z = lattice / scale[None, None, :, :]
    m = mask2[None, :, :, None]
    count = mask2.sum(dim=0).clamp_min(1.0)[None, :, None]

    A = torch.zeros_like(z)
    Yvar = A.clone()
    t = 1.0
    L = _cumulative_operator_lipschitz(O)
    step = 0.90 / L
    lam = lambda_channel[None, None, :]  # [1,1,C]
    last_delta = float("inf")
    used = 0

    for it in range(int(solver_iters)):
        D = torch.cumsum(Yvar, dim=1)
        shared = ((z - D) * m).sum(dim=1) / count
        residual = (shared[:, None, :, :] + D - z) * m
        grad = torch.flip(torch.cumsum(torch.flip(residual, dims=[1]), dim=1), dims=[1])
        grad[:, 0] = 0.0
        tmp = Yvar - step * grad

        # Group soft-threshold across the future-pattern axis for each origin/channel.
        norm = torch.sqrt(torch.sum(tmp.square(), dim=2) + EPS)  # [B,O,C]
        shrink = torch.clamp(1.0 - (step * lam) / norm, min=0.0)
        Anew = tmp * shrink[:, :, None, :]
        Anew[:, 0] = 0.0

        last_delta = float(torch.max(torch.abs(Anew - A)).item())
        used = it + 1
        if last_delta <= float(solver_tol):
            A = Anew
            break

        t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        Yvar = Anew + ((t - 1.0) / t_new) * (Anew - A)
        Yvar[:, 0] = 0.0
        A = Anew
        t = float(t_new)

    D = torch.cumsum(A, dim=1)
    shared = ((z - D) * m).sum(dim=1) / count
    current_takeover_std = D[:, -1]
    current_takeover = current_takeover_std * scale[None, :, :]
    raw_current = forecasts[:, -1]
    defended = raw_current - current_takeover

    origin_increment_score = torch.sqrt(torch.mean(A[:, 1:].square(), dim=2) + EPS)  # [B,O-1,C]
    channel_takeover_score = torch.sqrt(torch.mean(current_takeover_std.square(), dim=1) + EPS)  # [B,C]
    active_groups = origin_increment_score > 1e-6

    return {
        "defended_forecast": defended,
        "shared_future_std": shared,
        "takeover_current": current_takeover,
        "takeover_current_std": current_takeover_std,
        "origin_increment_std": A[:, 1:],
        "origin_increment_score": origin_increment_score,
        "channel_takeover_score": channel_takeover_score,
        "active_groups": active_groups,
        "iterations": used,
        "final_delta": last_delta,
        "step_size": float(step),
    }
