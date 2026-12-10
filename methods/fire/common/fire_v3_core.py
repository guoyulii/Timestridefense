from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import json

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-8


@dataclass
class FIREv3SafetyConfig:
    """Safety calibration and constrained-acceptance solver configuration."""

    abs_quantile: float = 0.99
    jump_quantile: float = 0.99
    solver_steps: int = 5
    solver_lr: float = 0.15
    safety_penalty: float = 50.0
    violation_tolerance: float = 0.05
    min_solver_steps: int = 2


class TorchChannelEnvelope(nn.Module):
    """Differentiable piecewise-linear view of ChannelFIRECalibrator.

    ChannelFIRECalibrator stores equal-mass (innovation, revision median, revision scale)
    curves.  FIRE-v3 needs to query these curves while optimizing accepted observations.
    Search-segment selection is discrete, but interpolation inside the selected segment is
    differentiable with respect to the queried innovation magnitude.
    """

    def __init__(self, centers: np.ndarray, medians: np.ndarray, scales: np.ndarray, counts: np.ndarray):
        super().__init__()
        centers = np.asarray(centers, np.float32)
        medians = np.asarray(medians, np.float32)
        scales = np.asarray(scales, np.float32)
        counts = np.asarray(counts, np.int64)
        C = centers.shape[0]

        xs, ms, ss = [], [], []
        max_len = 2
        for c in range(C):
            n = int(counts[c])
            x = centers[c, :n]
            m = medians[c, :n]
            s = scales[c, :n]
            good = np.isfinite(x) & np.isfinite(m) & np.isfinite(s)
            x, m, s = x[good], m[good], s[good]
            if len(x) == 0:
                raise ValueError(f"channel {c} has no valid envelope points")
            ux, inv = np.unique(x, return_inverse=True)
            if len(ux) != len(x):
                mm = np.zeros(len(ux), np.float64)
                sm = np.zeros(len(ux), np.float64)
                nn = np.zeros(len(ux), np.float64)
                for i, j in enumerate(inv):
                    mm[j] += float(m[i]); sm[j] += float(s[i]); nn[j] += 1.0
                x = ux.astype(np.float32)
                m = (mm / nn).astype(np.float32)
                s = (sm / nn).astype(np.float32)
            if len(x) == 1:
                # Constant curve: duplicate the point so interpolation remains well-defined.
                step = max(abs(float(x[0])) * 1e-3, 1e-3)
                x = np.asarray([x[0], x[0] + step], np.float32)
                m = np.asarray([m[0], m[0]], np.float32)
                s = np.asarray([s[0], s[0]], np.float32)
            xs.append(x); ms.append(m); ss.append(np.maximum(s, 1e-4))
            max_len = max(max_len, len(x))

        xpad = np.empty((C, max_len), np.float32)
        mpad = np.empty((C, max_len), np.float32)
        spad = np.empty((C, max_len), np.float32)
        lens = np.empty(C, np.int64)
        for c, (x, m, s) in enumerate(zip(xs, ms, ss)):
            n = len(x); lens[c] = n
            xpad[c, :n] = x; mpad[c, :n] = m; spad[c, :n] = s
            if n < max_len:
                # Strictly increasing harmless padding. Queries are clamped to the real end.
                base = float(x[-1])
                xpad[c, n:] = base + 1e4 * np.arange(1, max_len - n + 1, dtype=np.float32)
                mpad[c, n:] = m[-1]
                spad[c, n:] = s[-1]

        self.register_buffer("centers", torch.from_numpy(xpad))
        self.register_buffer("medians", torch.from_numpy(mpad))
        self.register_buffer("scales", torch.from_numpy(spad))
        self.register_buffer("lengths", torch.from_numpy(lens))

    @classmethod
    def from_calibrator(cls, calibrator) -> "TorchChannelEnvelope":
        return cls(
            calibrator.bin_centers,
            calibrator.bin_medians,
            calibrator.bin_scales,
            calibrator.bin_counts,
        )

    def forward(self, innovation_mag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if innovation_mag.ndim != 2:
            raise ValueError("innovation_mag must be [B,C]")
        # torch.searchsorted supports matching leading dimensions: [C,M] and [C,B].
        q = innovation_mag.transpose(0, 1).contiguous()  # [C,B]
        C = q.shape[0]
        row = torch.arange(C, device=q.device)[:, None]
        first = self.centers[:, 0:1]
        last_idx = (self.lengths - 1).clamp_min(1)
        last = self.centers[torch.arange(C, device=q.device), last_idx][:, None]
        qc = torch.maximum(torch.minimum(q, last), first)

        hi = torch.searchsorted(self.centers, qc, right=True)
        hi = torch.maximum(hi, torch.ones_like(hi))
        hi = torch.minimum(hi, last_idx[:, None])
        lo = hi - 1

        x0 = self.centers[row, lo]; x1 = self.centers[row, hi]
        m0 = self.medians[row, lo]; m1 = self.medians[row, hi]
        s0 = self.scales[row, lo]; s1 = self.scales[row, hi]
        t = (qc - x0) / (x1 - x0).clamp_min(1e-6)
        med = m0 + t * (m1 - m0)
        scale = (s0 + t * (s1 - s0)).clamp_min(1e-4)
        return med.transpose(0, 1), scale.transpose(0, 1)


def causal_origin_contrast(z: np.ndarray) -> np.ndarray:
    """Causal within-sweep contrast for z shaped [B,K,C]."""
    z = np.asarray(z, np.float32)
    if z.ndim != 3:
        raise ValueError("z must be [B,K,C]")
    out = np.zeros_like(z)
    for j in range(1, z.shape[1]):
        out[:, j, :] = z[:, j, :] - np.median(z[:, :j, :], axis=1)
    return out


def calibrate_safe_thresholds(
    z_sequence: np.ndarray,
    sweep_depth: int,
    abs_quantile: float,
    jump_quantile: float,
) -> Dict[str, np.ndarray]:
    """Calibrate per-channel absolute and origin-jump limits from chronology.

    z_sequence is the channel FIRE score for every adjacent chronological training
    transition, shape [N,C].  Absolute limits are per-channel conformal-style empirical
    quantiles. Jump limits are calibrated from the causal change relative to the previous
    up-to-(K-1) origins of the same channel.
    """
    z = np.asarray(z_sequence, np.float32)
    if z.ndim != 2:
        raise ValueError("z_sequence must be [N,C]")
    if not (0.5 < abs_quantile < 1.0 and 0.5 < jump_quantile < 1.0):
        raise ValueError("quantiles must be in (0.5,1)")
    abs_thr = np.quantile(z, abs_quantile, axis=0).astype(np.float32)

    K = max(2, int(sweep_depth))
    jumps = []
    for t in range(1, len(z)):
        left = max(0, t - (K - 1))
        baseline = np.median(z[left:t], axis=0)
        jumps.append(z[t] - baseline)
    jump_arr = np.asarray(jumps, np.float32)
    jump_thr = np.quantile(jump_arr, jump_quantile, axis=0).astype(np.float32)
    # A positive jump allowance is the meaningful quantity. A negative high-quantile
    # threshold can occur only for pathological flat channels; zero is conservative.
    jump_thr = np.maximum(jump_thr, 0.0).astype(np.float32)
    return {
        "abs_threshold": abs_thr,
        "jump_threshold": jump_thr,
        "jump_samples": jump_arr,
    }


def effective_thresholds(
    raw_z: np.ndarray,
    abs_threshold: np.ndarray,
    jump_threshold: np.ndarray,
) -> np.ndarray:
    """Return causal per-origin/per-channel safe z limits for [B,K,C] raw scores."""
    z = np.asarray(raw_z, np.float32)
    B, K, C = z.shape
    abs_t = np.asarray(abs_threshold, np.float32).reshape(1, 1, C)
    jump_t = np.asarray(jump_threshold, np.float32).reshape(1, 1, C)
    out = np.broadcast_to(abs_t, (B, K, C)).copy()
    for j in range(1, K):
        baseline = np.median(z[:, :j, :], axis=1, keepdims=True)
        local = baseline + jump_t
        out[:, j:j+1, :] = np.minimum(out[:, j:j+1, :], local)
    return out.astype(np.float32)


def distribution_summary(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, np.float64)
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


def save_safety_calibration(path: str | Path, cfg: FIREv3SafetyConfig, arrays: Dict[str, np.ndarray]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **arrays)
    with open(p.with_suffix(".json"), "w") as f:
        json.dump({
            "config": asdict(cfg),
            "abs_threshold": distribution_summary(arrays["abs_threshold"]),
            "jump_threshold": distribution_summary(arrays["jump_threshold"]),
        }, f, indent=2)
