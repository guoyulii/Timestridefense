from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import json

import numpy as np
import torch

EPS = 1e-8
MIN_SUFFIX_ORIGINS = 2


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
    qs = {
        "mean": np.mean(x), "q01": np.quantile(x, .01), "q05": np.quantile(x, .05),
        "q10": np.quantile(x, .10), "q25": np.quantile(x, .25),
        "q50": np.quantile(x, .50), "q75": np.quantile(x, .75),
        "q90": np.quantile(x, .90), "q95": np.quantile(x, .95),
        "q99": np.quantile(x, .99), "min": np.min(x), "max": np.max(x),
    }
    return {k: float(v) for k, v in qs.items()}


@dataclass
class FOGUExposureConfig:
    """Forecast-origin exposure configuration.

    The only statistical selectivity parameter is `isolation_fpr`.
    The exposure model is calibrated on a deterministic chronology subset and
    applied to every training window.  No attack metadata is used.
    """
    origin_depth: int = 6
    isolation_fpr: float = 0.01
    scale_floor_ratio: float = 0.05


def build_chronological_forecast_stacks(
    predictions: np.ndarray,
    current_indices: np.ndarray,
    origin_depth: int,
) -> np.ndarray:
    """Gather [B,O,H,C] ordered origin forecasts from a chronological prediction bank."""
    p = np.asarray(predictions, dtype=np.float32)
    idx = np.asarray(current_indices, dtype=np.int64)
    K = int(origin_depth)
    if p.ndim != 3:
        raise ValueError("predictions must be [N,H,C]")
    if np.any(idx < K) or np.any(idx >= len(p)):
        raise ValueError("current_indices out of range")
    return np.stack([p[idx - K + j] for j in range(K + 1)], axis=1).astype(np.float32)


def origin_lattice_numpy(forecasts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align forecast origins to the current origin's absolute future horizon."""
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
    """Robust normal cross-origin disagreement scale [H,C]."""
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
    """Zero before onset; progressive exposure to one at current origin."""
    O = int(num_origins)
    r = int(onset)
    if r <= 0 or r >= O:
        raise ValueError("invalid onset")
    a = np.zeros(O, dtype=dtype)
    n = O - r
    a[r:] = np.arange(1, n + 1, dtype=dtype) / float(n)
    return a


def _fit_suffix_candidate_numpy(
    z: np.ndarray,
    mask: np.ndarray,
    onset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit one free future-pattern suffix.

    Returns
    -------
    score: [B,C]
        Standardized explained takeover energy.
    Dstd: [B,H,C]
        Current-origin takeover proposal in standardized coordinates.
    """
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
    score = np.sqrt(np.sum(improvement, axis=1) / nq).astype(np.float32)
    return score, D


def best_suffix_exposure_numpy(
    forecast_stacks: np.ndarray,
    scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best suffix score, takeover proposal, and onset for every sample/channel."""
    lattice, mask = origin_lattice_numpy(forecast_stacks)
    z = lattice / scale[None, None, :, :]
    onsets = candidate_onsets(z.shape[1])
    scores, ds = [], []
    for r in onsets.tolist():
        s, d = _fit_suffix_candidate_numpy(z, mask, int(r))
        scores.append(s)
        ds.append(d)
    S = np.stack(scores, axis=1)  # [B,R,C]
    D = np.stack(ds, axis=1)      # [B,R,H,C]
    best_idx = np.argmax(S, axis=1)  # [B,C]
    B, R, C = S.shape
    H = D.shape[2]
    best_score = np.take_along_axis(S, best_idx[:, None, :], axis=1).squeeze(1)
    gather = np.broadcast_to(best_idx[:, None, None, :], (B, 1, H, C))
    best_D = np.take_along_axis(D, gather, axis=1).squeeze(1)
    best_onset = onsets[best_idx]
    return (
        best_score.astype(np.float32),
        best_D.astype(np.float32),
        best_onset.astype(np.int16),
    )


class FOGUExposureCalibrator:
    """Per-channel forecast-origin exposure calibration."""

    def __init__(self, cfg: FOGUExposureConfig):
        self.cfg = cfg
        self.scale: np.ndarray | None = None
        self.threshold_channel: np.ndarray | None = None

    def fit(self, forecast_stacks: np.ndarray) -> Dict[str, object]:
        s = np.asarray(forecast_stacks, dtype=np.float32)
        if s.ndim != 4:
            raise ValueError("forecast_stacks must be [B,O,H,C]")
        if s.shape[1] != int(self.cfg.origin_depth) + 1:
            raise ValueError("origin count does not match origin_depth")
        self.scale = _scale_from_calibration_stacks(
            s, float(self.cfg.scale_floor_ratio)
        )
        score, _, _ = best_suffix_exposure_numpy(s, self.scale)
        q = 1.0 - float(self.cfg.isolation_fpr)
        self.threshold_channel = np.quantile(score, q, axis=0).astype(np.float32)
        self.threshold_channel = np.maximum(self.threshold_channel, 1e-6)
        return {
            "n_calibration_stacks": int(len(s)),
            "num_origins": int(s.shape[1]),
            "pred_len": int(s.shape[2]),
            "num_channels": int(s.shape[3]),
            "candidate_onsets": [int(x) for x in candidate_onsets(s.shape[1]).tolist()],
            "isolation_fpr": float(self.cfg.isolation_fpr),
            "scale": distribution_summary(self.scale),
            "threshold_channel": distribution_summary(self.threshold_channel),
            "null_best_suffix_score": distribution_summary(score),
        }

    def save(self, output_dir: str | Path, summary: Dict[str, object]) -> None:
        if self.scale is None or self.threshold_channel is None:
            raise RuntimeError("fit calibrator first")
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p / "fogu_exposure_calibration.npz",
            scale=self.scale,
            threshold_channel=self.threshold_channel,
        )
        with open(p / "fogu_exposure_calibration.json", "w") as f:
            json.dump({"config": asdict(self.cfg), "summary": summary}, f, indent=2)

    @classmethod
    def load(cls, output_dir: str | Path) -> "FOGUExposureCalibrator":
        p = Path(output_dir)
        with open(p / "fogu_exposure_calibration.json", "r") as f:
            meta = json.load(f)
        obj = cls(FOGUExposureConfig(**meta["config"]))
        a = np.load(p / "fogu_exposure_calibration.npz")
        obj.scale = a["scale"].astype(np.float32)
        obj.threshold_channel = a["threshold_channel"].astype(np.float32)
        return obj


def make_training_exposure(
    score: np.ndarray,
    Dstd: np.ndarray,
    threshold_channel: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Convert forecast-origin evidence into repair weights.

    Suspicious coordinates are the calibrated upper-tail events.
    Their horizon weights come from the absolute takeover proposal, so unlearning
    focuses on the forecast positions implicated by the origin transition.

    Reliable weights are continuous:
        w_R = max(1 - score / threshold, 0)^2
    so highly origin-consistent coordinates anchor clean functionality, while
    borderline coordinates contribute little and suspicious coordinates contribute zero.
    """
    score = np.asarray(score, dtype=np.float32)
    Dstd = np.asarray(Dstd, dtype=np.float32)
    thr = np.asarray(threshold_channel, dtype=np.float32)
    if score.ndim != 2 or Dstd.ndim != 3:
        raise ValueError("score [N,C], Dstd [N,H,C] required")
    if Dstd.shape[0] != score.shape[0] or Dstd.shape[2] != score.shape[1]:
        raise ValueError("score/Dstd shape mismatch")
    ratio = score / np.maximum(thr[None, :], 1e-6)
    suspicious = ratio > 1.0

    a = np.abs(Dstd)
    denom = np.sum(a, axis=1, keepdims=True)
    horizon_weight = np.where(denom > EPS, a / (denom + EPS), 0.0)
    horizon_weight *= suspicious[:, None, :].astype(np.float32)

    reliable_weight = np.square(np.clip(1.0 - ratio, 0.0, 1.0)).astype(np.float32)

    return {
        "score_ratio": ratio.astype(np.float32),
        "suspicious": suspicious.astype(np.uint8),
        "suspicious_horizon_weight": horizon_weight.astype(np.float32),
        "reliable_weight": reliable_weight.astype(np.float32),
    }


def _replace_none(g: torch.Tensor | None, p: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(p) if g is None else g


def gradient_inner(
    ga: Sequence[torch.Tensor | None],
    gb: Sequence[torch.Tensor | None],
    params: Sequence[torch.Tensor],
) -> torch.Tensor:
    out = None
    for a, b, p in zip(ga, gb, params):
        aa = _replace_none(a, p)
        bb = _replace_none(b, p)
        v = torch.sum(aa * bb)
        out = v if out is None else out + v
    if out is None:
        raise ValueError("empty parameter list")
    return out


def gradient_norm_sq(
    grads: Sequence[torch.Tensor | None],
    params: Sequence[torch.Tensor],
) -> torch.Tensor:
    out = None
    for g, p in zip(grads, params):
        gg = _replace_none(g, p)
        v = torch.sum(gg * gg)
        out = v if out is None else out + v
    if out is None:
        raise ValueError("empty parameter list")
    return out


def projected_erase_direction(
    suspicious_grads: Sequence[torch.Tensor | None],
    reliable_grads: Sequence[torch.Tensor | None],
    params: Sequence[torch.Tensor],
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    """Project suspicious-loss ascent onto the reliable non-increase halfspace.

    Desired direction is +g_P.  To first order, reliable loss changes by
        g_R^T d.
    Enforce g_R^T d <= 0.

    This is the Euclidean projection:
        d = g_P                                  if g_R^T g_P <= 0
        d = g_P - (g_R^T g_P / ||g_R||^2) g_R  otherwise.
    """
    dot = gradient_inner(suspicious_grads, reliable_grads, params)
    nr = gradient_norm_sq(reliable_grads, params).clamp_min(EPS)
    coeff = torch.clamp(dot / nr, min=0.0)
    direction = []
    for gp, gr, p in zip(suspicious_grads, reliable_grads, params):
        gpp = _replace_none(gp, p)
        grr = _replace_none(gr, p)
        direction.append(gpp - coeff * grr)
    ns = gradient_norm_sq(suspicious_grads, params).sqrt()
    nd = torch.sqrt(sum(torch.sum(d * d) for d in direction))
    return direction, {
        "grad_dot": float(dot.detach().cpu()),
        "projection_coeff": float(coeff.detach().cpu()),
        "suspicious_grad_norm": float(ns.detach().cpu()),
        "direction_norm": float(nd.detach().cpu()),
        "constraint_active": float((dot > 0).detach().cpu()),
    }


def projected_recovery_direction(
    suspicious_grads: Sequence[torch.Tensor | None],
    reliable_grads: Sequence[torch.Tensor | None],
    params: Sequence[torch.Tensor],
) -> Tuple[List[torch.Tensor], Dict[str, float]]:
    """Project reliable descent so it cannot re-learn suspicious supervision.

    Desired recovery direction is -g_R.  To keep suspicious loss from decreasing:
        g_P^T d >= 0.

    If -g_R violates the constraint, project it onto the boundary.
    """
    dot_pr = gradient_inner(suspicious_grads, reliable_grads, params)
    ns2 = gradient_norm_sq(suspicious_grads, params).clamp_min(EPS)
    # g_P^T (-g_R) = -dot_pr. Violation when dot_pr > 0.
    coeff = torch.clamp(dot_pr / ns2, min=0.0)
    direction = []
    for gp, gr, p in zip(suspicious_grads, reliable_grads, params):
        gpp = _replace_none(gp, p)
        grr = _replace_none(gr, p)
        direction.append(-grr + coeff * gpp)
    nr = gradient_norm_sq(reliable_grads, params).sqrt()
    nd = torch.sqrt(sum(torch.sum(d * d) for d in direction))
    return direction, {
        "grad_dot": float(dot_pr.detach().cpu()),
        "projection_coeff": float(coeff.detach().cpu()),
        "reliable_grad_norm": float(nr.detach().cpu()),
        "direction_norm": float(nd.detach().cpu()),
        "constraint_active": float((dot_pr > 0).detach().cpu()),
    }


@torch.no_grad()
def apply_direction(
    params: Sequence[torch.nn.Parameter],
    direction: Sequence[torch.Tensor],
    lr: float,
    max_norm: float,
) -> float:
    """Apply one manual projected-gradient step; returns the applied direction norm."""
    norm = torch.sqrt(sum(torch.sum(d * d) for d in direction)).clamp_min(EPS)
    scale = min(1.0, float(max_norm) / float(norm.detach().cpu())) if max_norm > 0 else 1.0
    for p, d in zip(params, direction):
        p.add_(float(lr) * float(scale) * d)
    return float(norm.detach().cpu()) * float(scale)
