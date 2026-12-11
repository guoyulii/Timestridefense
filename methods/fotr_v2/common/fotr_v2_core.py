from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple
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
class FOTRv2Config:
    """Suffix-takeover calibration.

    calibration_fpr is the only statistical selectivity parameter.
    MIN_SUFFIX_ORIGINS is fixed at 2: a one-origin deviation is treated as an ordinary
    forecast update rather than a persistent takeover.
    """

    sweep_depth: int = 6
    calibration_fpr: float = 0.01
    scale_floor_ratio: float = 0.05


def build_backward_origin_histories(
    current_history: np.ndarray,
    raw_series: np.ndarray,
    current_start_idx: int,
    sweep_depth: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Construct legal earlier origins without attack metadata."""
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
    """Gather [B,O,H,C] ordered origin forecasts from a chronological prediction bank."""
    p = np.asarray(predictions, dtype=np.float32)
    idx = np.asarray(current_indices, dtype=np.int64)
    K = int(sweep_depth)
    if p.ndim != 3:
        raise ValueError("predictions must be [N,H,C]")
    if np.any(idx < K) or np.any(idx >= len(p)):
        raise ValueError("current_indices out of range")
    return np.stack([p[idx - K + j] for j in range(K + 1)], axis=1).astype(np.float32)


def origin_lattice_numpy(forecasts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align all origins to the current origin's absolute future horizon."""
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
    """All persistent suffix onsets.

    The suffix must contain at least two origins.  Origin 0 is allowed to be the only
    pre-onset origin; the normal-calibration threshold handles its higher uncertainty.
    """
    O = int(num_origins)
    last = O - MIN_SUFFIX_ORIGINS
    if last < 1:
        raise ValueError("need at least three origins for suffix takeover")
    return np.arange(1, last + 1, dtype=np.int64)


def suffix_basis(num_origins: int, onset: int, dtype=np.float32) -> np.ndarray:
    """Minimum-complexity progressive takeover basis.

    Before onset the exposure is zero.  Inside the suffix it increases linearly and is
    normalized to one at the current origin.  The fitted coefficient is therefore the
    current-origin takeover pattern directly.
    """
    O = int(num_origins)
    r = int(onset)
    if r <= 0 or r >= O:
        raise ValueError("onset must be inside the origin path")
    a = np.zeros(O, dtype=dtype)
    n = O - r
    a[r:] = np.arange(1, n + 1, dtype=dtype) / float(n)
    return a


def _fit_suffix_candidate_numpy(
    z: np.ndarray,
    mask: np.ndarray,
    onset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Unpenalized masked regression for one onset.

    z: [B,O,H,C] standardized aligned forecasts.
    Returns:
      score [B,C] -- RMS standardized explained takeover energy;
      D [B,H,C]  -- debiased current-origin takeover (basis(current)=1).
    """
    B, O, H, C = z.shape
    a = suffix_basis(O, onset).reshape(1, O, 1, 1)
    m = mask.reshape(1, O, H, 1)
    n = np.maximum(m.sum(axis=1), 1.0)  # [1,H,1]
    mean_a = (m * a).sum(axis=1) / n  # [1,H,1]
    mean_z = (m * z).sum(axis=1) / n  # [B,H,C]
    ac = (a - mean_a[:, None, :, :]) * m
    sxx = np.sum(ac * ac, axis=1)  # [1,H,1]
    sxc = np.sum(ac * (z - mean_z[:, None, :, :]) * m, axis=1)  # [B,H,C]
    identifiable = sxx > 1e-8
    D = np.where(identifiable, sxc / (sxx + EPS), 0.0).astype(np.float32)
    improvement = np.where(identifiable, D * D * sxx, 0.0)
    nq = np.maximum(np.sum(identifiable, axis=1), 1.0)  # [1,1]
    score = np.sqrt(np.sum(improvement, axis=1) / nq + 0.0).astype(np.float32)
    return score, D


def suffix_scores_numpy(
    forecast_stacks: np.ndarray,
    scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return candidate scores [B,R,C] and onset indices [R]."""
    lattice, mask = origin_lattice_numpy(forecast_stacks)
    z = lattice / scale[None, None, :, :]
    onsets = candidate_onsets(z.shape[1])
    scores = []
    for r in onsets.tolist():
        s, _ = _fit_suffix_candidate_numpy(z, mask, int(r))
        scores.append(s)
    return np.stack(scores, axis=1).astype(np.float32), onsets


class FOTRv2Calibrator:
    """Calibrate a per-channel threshold for the best suffix model under normal chronology."""

    def __init__(self, cfg: FOTRv2Config):
        self.cfg = cfg
        self.scale: np.ndarray | None = None
        self.threshold_channel: np.ndarray | None = None
        self.onsets: np.ndarray | None = None

    def fit(self, forecast_stacks: np.ndarray) -> Dict[str, object]:
        s = np.asarray(forecast_stacks, dtype=np.float32)
        if s.ndim != 4:
            raise ValueError("forecast_stacks must be [B,O,H,C]")
        if s.shape[1] != int(self.cfg.sweep_depth) + 1:
            raise ValueError("origin count does not match sweep_depth")

        self.scale = _scale_from_calibration_stacks(s, float(self.cfg.scale_floor_ratio))
        cand_scores, onsets = suffix_scores_numpy(s, self.scale)
        best = np.max(cand_scores, axis=1)  # [B,C], max already accounts for onset search
        q = 1.0 - float(self.cfg.calibration_fpr)
        self.threshold_channel = np.quantile(best, q, axis=0).astype(np.float32)
        self.threshold_channel = np.maximum(self.threshold_channel, 1e-6)
        self.onsets = onsets.astype(np.int64)

        return {
            "n_calibration_stacks": int(len(s)),
            "num_origins": int(s.shape[1]),
            "pred_len": int(s.shape[2]),
            "num_channels": int(s.shape[3]),
            "candidate_onsets": [int(x) for x in self.onsets.tolist()],
            "calibration_fpr": float(self.cfg.calibration_fpr),
            "scale": distribution_summary(self.scale),
            "threshold_channel": distribution_summary(self.threshold_channel),
            "null_best_suffix_score": distribution_summary(best),
        }

    def save(self, output_dir: str | Path, summary: Dict[str, object] | None = None) -> None:
        if self.scale is None or self.threshold_channel is None or self.onsets is None:
            raise RuntimeError("fit calibrator first")
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p / "fotr_v2_calibration.npz",
            scale=self.scale,
            threshold_channel=self.threshold_channel,
            onsets=self.onsets,
        )
        with open(p / "fotr_v2_calibration.json", "w") as f:
            json.dump({"config": asdict(self.cfg), "summary": summary or {}}, f, indent=2)

    @classmethod
    def load(cls, output_dir: str | Path) -> "FOTRv2Calibrator":
        p = Path(output_dir)
        with open(p / "fotr_v2_calibration.json", "r") as f:
            meta = json.load(f)
        obj = cls(FOTRv2Config(**meta["config"]))
        a = np.load(p / "fotr_v2_calibration.npz")
        obj.scale = a["scale"].astype(np.float32)
        obj.threshold_channel = a["threshold_channel"].astype(np.float32)
        obj.onsets = a["onsets"].astype(np.int64)
        return obj


def _fit_suffix_candidate_torch(
    z: torch.Tensor,
    mask: torch.Tensor,
    onset: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, O, H, C = z.shape
    a_np = suffix_basis(O, int(onset))
    a = torch.as_tensor(a_np, device=z.device, dtype=z.dtype).view(1, O, 1, 1)
    m = mask.view(1, O, H, 1)
    n = m.sum(dim=1).clamp_min(1.0)
    mean_a = (m * a).sum(dim=1) / n
    mean_z = (m * z).sum(dim=1) / n
    ac = (a - mean_a[:, None, :, :]) * m
    sxx = (ac * ac).sum(dim=1)
    sxz = (ac * (z - mean_z[:, None, :, :]) * m).sum(dim=1)
    identifiable = sxx > 1e-8
    D = torch.where(identifiable, sxz / (sxx + EPS), torch.zeros_like(sxz))
    improvement = torch.where(identifiable, D.square() * sxx, torch.zeros_like(D))
    nq = identifiable.sum(dim=1).clamp_min(1.0)
    score = torch.sqrt(improvement.sum(dim=1) / nq)
    return score, D


@torch.no_grad()
def solve_suffix_takeover_torch(
    forecasts: torch.Tensor,
    scale: torch.Tensor,
    threshold_channel: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Closed-form suffix selection followed by debiased takeover refit.

    For every candidate onset r and channel c:

        aligned forecast = shared future + a_r(origin) * D_r(future,channel) + noise

    where a_r is zero before r and rises linearly to one at the current origin.
    Each candidate is fit by masked least squares.  Normal chronology calibrates the
    maximum candidate score per channel, so onset search itself is already included in
    the null threshold.

    Once a suffix is selected, its unpenalized D is used in full.  There is no lasso/group
    shrinkage and no iterative numerical solver.  The current-origin residual not explained
    by the shared suffix takeover is retained automatically.
    """
    if forecasts.ndim != 4:
        raise ValueError("forecasts must be [B,O,H,C]")
    B, O, H, C = forecasts.shape
    if tuple(scale.shape) != (H, C):
        raise ValueError(f"scale must be {(H, C)}")
    if tuple(threshold_channel.shape) != (C,):
        raise ValueError(f"threshold_channel must be {(C,)}")

    lattice, mask = origin_lattice_torch(forecasts)
    z = lattice / scale[None, None, :, :]
    onsets_np = candidate_onsets(O)

    cand_scores = []
    cand_D = []
    for r in onsets_np.tolist():
        score, D = _fit_suffix_candidate_torch(z, mask, int(r))
        cand_scores.append(score)
        cand_D.append(D)
    scores = torch.stack(cand_scores, dim=1)  # [B,R,C]
    Ds = torch.stack(cand_D, dim=1)  # [B,R,H,C]

    best_score, best_idx = torch.max(scores, dim=1)  # [B,C]
    onset_values = torch.as_tensor(onsets_np, device=forecasts.device, dtype=torch.long)
    best_onset = onset_values[best_idx]  # [B,C]
    active = best_score > threshold_channel[None, :]

    # Gather the unpenalized D belonging to each sample/channel's selected onset.
    gather_idx = best_idx[:, None, None, :].expand(B, 1, H, C)
    best_D = torch.gather(Ds, dim=1, index=gather_idx).squeeze(1)  # [B,H,C]
    best_D = torch.where(active[:, None, :], best_D, torch.zeros_like(best_D))

    takeover = best_D * scale[None, :, :]
    raw_current = forecasts[:, -1]
    defended = raw_current - takeover
    reported_onset = torch.where(active, best_onset, torch.full_like(best_onset, -1))

    return {
        "defended_forecast": defended,
        "takeover_current": takeover,
        "takeover_current_std": best_D,
        "channel_takeover_score": best_score,
        "onset_index": reported_onset,
        "active_channels": active,
        "candidate_scores": scores,
    }
