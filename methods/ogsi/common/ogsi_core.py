from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8
MIN_SUFFIX_ORIGINS = 2


def distribution_summary(x: np.ndarray) -> Dict[str, float]:
    a = np.asarray(x, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {}
    return {
        "mean": float(np.mean(a)),
        "q01": float(np.quantile(a, 0.01)),
        "q05": float(np.quantile(a, 0.05)),
        "q10": float(np.quantile(a, 0.10)),
        "q25": float(np.quantile(a, 0.25)),
        "q50": float(np.quantile(a, 0.50)),
        "q75": float(np.quantile(a, 0.75)),
        "q90": float(np.quantile(a, 0.90)),
        "q95": float(np.quantile(a, 0.95)),
        "q99": float(np.quantile(a, 0.99)),
        "min": float(np.min(a)),
        "max": float(np.max(a)),
    }


def _mad(x: np.ndarray, axis=0) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis)


def robust_scale(x: np.ndarray, axis=0, floor=None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    scale = 1.4826 * _mad(a, axis=axis)
    if floor is None:
        ref = np.median(np.abs(a), axis=axis)
        floor = np.maximum(ref * 1e-3, 1e-4)
    return np.maximum(scale, floor).astype(np.float32)


def build_chronological_forecast_stacks(
    predictions: np.ndarray,
    current_indices: np.ndarray,
    sweep_depth: int,
) -> np.ndarray:
    """Exact chronological stack convention used by the validated FOTR-v2 line."""
    p = np.asarray(predictions, dtype=np.float32)
    idx = np.asarray(current_indices, dtype=np.int64)
    K = int(sweep_depth)
    if p.ndim != 3:
        raise ValueError("predictions must be [N,H,C]")
    if np.any(idx < K) or np.any(idx >= len(p)):
        raise ValueError("current_indices out of range")
    return np.stack([p[idx - K + j] for j in range(K + 1)], axis=1).astype(np.float32)


def origin_lattice_numpy(forecasts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align origins to the current origin's absolute future."""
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


def _scale_from_calibration_stacks(stacks: np.ndarray, floor_ratio: float) -> np.ndarray:
    """FOTR-v2 robust normal cross-origin disagreement scale [H,C]."""
    f = np.asarray(stacks, dtype=np.float32)
    B, O, H, C = f.shape
    K = O - 1
    scales = np.zeros((H, C), dtype=np.float32)
    valid_q: List[int] = []
    for q in range(H):
        vals = []
        for j in range(O):
            h = K - j + q
            if 0 <= h < H:
                vals.append(f[:, j, h, :])
        v = np.stack(vals, axis=1)
        if v.shape[1] >= 2:
            center = np.median(v, axis=1, keepdims=True)
            residual = (v - center).reshape(-1, C)
            ref = np.median(np.abs(v.reshape(-1, C)), axis=0)
            floor = np.maximum(ref * float(floor_ratio) * 1e-2, 1e-4)
            scales[q] = robust_scale(residual, axis=0, floor=floor)
            valid_q.append(q)
    if not valid_q:
        raise RuntimeError("no future position has cross-origin overlap")
    for q in range(H):
        if np.all(scales[q] == 0):
            nearest = min(valid_q, key=lambda z: abs(z - q))
            scales[q] = scales[nearest]
    return np.maximum(scales, 1e-4).astype(np.float32)


def candidate_onsets(num_origins: int) -> np.ndarray:
    O = int(num_origins)
    last = O - MIN_SUFFIX_ORIGINS
    if last < 1:
        raise ValueError("need at least three origins")
    return np.arange(1, last + 1, dtype=np.int64)


def suffix_basis(num_origins: int, onset: int, dtype=np.float32) -> np.ndarray:
    O = int(num_origins)
    r = int(onset)
    if r <= 0 or r >= O:
        raise ValueError("invalid suffix onset")
    a = np.zeros(O, dtype=dtype)
    n = O - r
    a[r:] = np.arange(1, n + 1, dtype=dtype) / float(n)
    return a


def _fit_suffix_candidate_numpy(
    z: np.ndarray,
    mask: np.ndarray,
    onset: int,
) -> np.ndarray:
    """Return FOTR-v2 standardized explained takeover score [B,C]."""
    B, O, H, C = z.shape
    a = suffix_basis(O, onset).reshape(1, O, 1, 1)
    m = mask.reshape(1, O, H, 1)
    n = np.maximum(m.sum(axis=1), 1.0)
    mean_a = (m * a).sum(axis=1) / n
    mean_z = (m * z).sum(axis=1) / n
    ac = (a - mean_a[:, None, :, :]) * m
    sxx = np.sum(ac * ac, axis=1)
    sxz = np.sum(ac * (z - mean_z[:, None, :, :]) * m, axis=1)
    identifiable = sxx > 1e-8
    D = np.where(identifiable, sxz / (sxx + EPS), 0.0).astype(np.float32)
    improvement = np.where(identifiable, D * D * sxx, 0.0)
    nq = np.maximum(np.sum(identifiable, axis=1), 1.0)
    return np.sqrt(np.sum(improvement, axis=1) / nq).astype(np.float32)


def fotr_v2_scores_numpy(
    forecast_stacks: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    lattice, mask = origin_lattice_numpy(forecast_stacks)
    z = lattice / scale[None, None, :, :]
    cand = [
        _fit_suffix_candidate_numpy(z, mask, int(r))
        for r in candidate_onsets(z.shape[1]).tolist()
    ]
    return np.max(np.stack(cand, axis=1), axis=1).astype(np.float32)


@dataclass
class ExposureConfig:
    sweep_depth: int = 6
    calibration_fpr: float = 0.01
    scale_floor_ratio: float = 0.05


def calibrate_exposure(
    forecast_stacks: np.ndarray,
    cfg: ExposureConfig,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    stacks = np.asarray(forecast_stacks, dtype=np.float32)
    scale = _scale_from_calibration_stacks(stacks, float(cfg.scale_floor_ratio))
    best = fotr_v2_scores_numpy(stacks, scale)
    q = 1.0 - float(cfg.calibration_fpr)
    threshold = np.quantile(best, q, axis=0).astype(np.float32)
    threshold = np.maximum(threshold, 1e-6)
    return scale, threshold, {
        "n_calibration_stacks": int(len(stacks)),
        "num_origins": int(stacks.shape[1]),
        "pred_len": int(stacks.shape[2]),
        "num_channels": int(stacks.shape[3]),
        "candidate_onsets": [int(x) for x in candidate_onsets(stacks.shape[1])],
        "calibration_fpr": float(cfg.calibration_fpr),
        "scale": distribution_summary(scale),
        "threshold_channel": distribution_summary(threshold),
        "null_best_suffix_score": distribution_summary(best),
    }


def score_ratio_to_reliability(score_ratio: np.ndarray) -> np.ndarray:
    """Continuous reliability already validated in the FOGU exposure bank.

    w = [1-rho]_+^2, rho = FOTR-v2 score / calibrated channel threshold.
    """
    rho = np.asarray(score_ratio, dtype=np.float32)
    return np.square(np.clip(1.0 - rho, 0.0, 1.0)).astype(np.float32)


def weighted_median_1d(values: np.ndarray, weights: np.ndarray) -> float:
    x = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    good = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[good], w[good]
    if x.size == 0:
        return float("nan")
    order = np.argsort(x)
    x, w = x[order], w[order]
    cdf = np.cumsum(w)
    idx = int(np.searchsorted(cdf, 0.5 * cdf[-1], side="left"))
    return float(x[min(idx, len(x) - 1)])


def calibrate_revision_envelope(
    predictions: np.ndarray,
    reliability: np.ndarray,
    calibration_fpr: float,
    scale_floor_ratio: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, object]]:
    """Normal adjacent-origin revision envelope after reliable warm-up.

    pred[i, h] and pred[i-1, h+1] refer to the same absolute future.
    Only pairs trusted at both origins shape the envelope.  Reliability is used as
    a continuous weight, avoiding a second clean/poison threshold.
    """
    p = np.asarray(predictions, dtype=np.float32)
    w = np.asarray(reliability, dtype=np.float32)
    if p.ndim != 3 or w.ndim != 2:
        raise ValueError("predictions [N,H,C], reliability [N,C] required")
    if p.shape[0] != w.shape[0] or p.shape[2] != w.shape[1]:
        raise ValueError("prediction/reliability shape mismatch")
    if p.shape[0] < 2 or p.shape[1] < 2:
        raise ValueError("need at least two origins and two horizons")

    revision = p[1:, :-1, :] - p[:-1, 1:, :]  # [N-1,H-1,C]
    pair_w = np.minimum(w[1:], w[:-1]).astype(np.float32)  # [N-1,C]
    N1, H1, C = revision.shape
    center = np.zeros((H1, C), dtype=np.float32)
    scale = np.zeros((H1, C), dtype=np.float32)

    for h in range(H1):
        for c in range(C):
            vals = revision[:, h, c]
            ww = pair_w[:, c]
            med = weighted_median_1d(vals, ww)
            if not np.isfinite(med):
                med = float(np.median(vals))
            dev = np.abs(vals - med)
            mad = weighted_median_1d(dev, ww)
            if not np.isfinite(mad):
                mad = float(np.median(dev))
            robust = 1.4826 * float(mad)
            ref = weighted_median_1d(np.abs(vals), ww)
            if not np.isfinite(ref):
                ref = float(np.median(np.abs(vals)))
            floor = max(float(ref) * float(scale_floor_ratio), 1e-4)
            center[h, c] = med
            scale[h, c] = max(robust, floor)

    z = float(NormalDist().inv_cdf(1.0 - float(calibration_fpr) / 2.0))
    radius = (z * scale).astype(np.float32)
    summary = {
        "calibration_fpr": float(calibration_fpr),
        "normal_z": z,
        "pair_reliability": distribution_summary(pair_w),
        "revision": distribution_summary(revision),
        "center": distribution_summary(center),
        "scale": distribution_summary(scale),
        "radius": distribution_summary(radius),
    }
    return center, scale, radius, summary


def bounded_origin_invariance_loss(
    current_pred: torch.Tensor,
    previous_pred: torch.Tensor,
    center: torch.Tensor,
    radius: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Channel-wise loss outside the normal adjacent-origin revision envelope.

    current_pred, previous_pred: [B,H,C] in raw units.
    previous_pred is detached inside this function, so the earlier origin is the
    one-way behavioral anchor.  Returns:
      loss_bc [B,C]
      excess [B,H-1,C]
    """
    if current_pred.shape != previous_pred.shape:
        raise ValueError("current/previous prediction shape mismatch")
    if current_pred.ndim != 3:
        raise ValueError("predictions must be [B,H,C]")
    B, H, C = current_pred.shape
    if tuple(center.shape) != (H - 1, C) or tuple(radius.shape) != (H - 1, C):
        raise ValueError("revision envelope shape mismatch")

    prev = previous_pred.detach()
    delta = current_pred[:, :-1, :] - prev[:, 1:, :]
    excess = torch.relu(
        torch.abs(delta - center[None, :, :]) - radius[None, :, :]
    )
    loss = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none")
    return loss.mean(dim=1), excess


def ogsi_mix_loss(
    supervised_loss_bc: torch.Tensor,
    invariance_loss_bc: torch.Tensor,
    current_reliability_bc: torch.Tensor,
    previous_reliability_bc: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Primary OGSI objective with no free balancing coefficient.

    Reliable current supervision receives ordinary forecasting loss.
    Invariance is used only when the current origin is untrusted and the preceding
    origin is trusted enough to act as an anchor:

        gate = (1 - w_i) * w_{i-1}

    Thus a suspicious origin is never anchored to an equally suspicious predecessor.
    Both terms are SmoothL1 errors in raw forecasting units.
    """
    w = current_reliability_bc.clamp(0.0, 1.0)
    wp = previous_reliability_bc.clamp(0.0, 1.0)
    gate = (1.0 - w) * wp
    term_sup = w * supervised_loss_bc
    term_inv = gate * invariance_loss_bc
    loss = (term_sup + term_inv).mean()
    return loss, {
        "supervision_weight": w,
        "invariance_gate": gate,
        "weighted_supervised": term_sup,
        "weighted_invariance": term_inv,
    }
