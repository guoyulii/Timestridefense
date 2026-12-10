from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple
import json

import numpy as np

EPS = 1e-8


def _mad(x: np.ndarray, axis=None, keepdims=False) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis, keepdims=keepdims)


def _robust_scale(x: np.ndarray, axis=0, floor_ratio: float = 1e-3) -> np.ndarray:
    s = 1.4826 * _mad(x, axis=axis, keepdims=False)
    ref = float(np.nanmedian(np.abs(x)))
    floor = max(ref * floor_ratio, 1e-6)
    return np.maximum(s, floor).astype(np.float32)


@dataclass
class ChannelFIREConfig:
    """Configuration for the diagnostic channel-resolved FIRE envelope.

    This module is diagnostic. It does not change model predictions and does not use
    attack labels, attacked variables, trigger length, or target pattern during scoring.
    """

    n_bins: int = 64
    min_bin_count: int = 64
    calibration_fpr: float = 0.001
    scale_floor_ratio: float = 0.10


class ChannelFIRECalibrator:
    """Channel-resolved innovation -> revision calibration.

    For each channel c, define

        I_c = |innovation_c| / robust_scale(innovation_c)
        R_c = RMS_h(revision_{h,c} / robust_scale(revision_{h,c})).

    A robust conditional envelope R_c | I_c is estimated independently for each channel
    with equal-mass bins. The resulting z-score answers whether the revision of channel c
    is unusually large given the newly revealed information on that same channel.

    The calibrator is attack-agnostic. Attack metadata is only used later by the caller
    for oracle diagnostics.
    """

    def __init__(self, cfg: ChannelFIREConfig):
        self.cfg = cfg
        self.innovation_scale: Optional[np.ndarray] = None  # [C]
        self.revision_scale: Optional[np.ndarray] = None  # [H-1,C]
        self.bin_centers: Optional[np.ndarray] = None  # [C,B]
        self.bin_medians: Optional[np.ndarray] = None  # [C,B]
        self.bin_scales: Optional[np.ndarray] = None  # [C,B]
        self.bin_counts: Optional[np.ndarray] = None  # [C]
        self.threshold_z: Optional[float] = None
        self.calibration_z_sample: Optional[np.ndarray] = None

    def _channel_summaries(
        self, innovations: np.ndarray, revisions: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.innovation_scale is None or self.revision_scale is None:
            raise RuntimeError("Call fit() first.")
        innovations = np.asarray(innovations, dtype=np.float32)
        revisions = np.asarray(revisions, dtype=np.float32)
        if innovations.ndim != 2 or revisions.ndim != 3:
            raise ValueError("innovations must be [N,C], revisions must be [N,H-1,C]")
        I = np.abs(innovations) / self.innovation_scale[None, :]
        r_std = revisions / self.revision_scale[None, :, :]
        R = np.sqrt(np.mean(np.square(r_std), axis=1) + EPS)
        return I.astype(np.float32), R.astype(np.float32)

    @staticmethod
    def _dedupe_curve(x: np.ndarray, y1: np.ndarray, y2: np.ndarray):
        if len(x) <= 1:
            return x, y1, y2
        # Equal-mass bins can share identical centers on quantized/flat signals. Average
        # duplicate centers so np.interp receives a strictly increasing support.
        ux, inv = np.unique(x, return_inverse=True)
        if len(ux) == len(x):
            return x, y1, y2
        a = np.zeros(len(ux), dtype=np.float64)
        b = np.zeros(len(ux), dtype=np.float64)
        n = np.zeros(len(ux), dtype=np.float64)
        for i, j in enumerate(inv):
            a[j] += float(y1[i])
            b[j] += float(y2[i])
            n[j] += 1.0
        return ux.astype(np.float32), (a / n).astype(np.float32), (b / n).astype(np.float32)

    def _stats_for_queries(self, Iq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.bin_centers is None or self.bin_counts is None:
            raise RuntimeError("Call fit() first.")
        Iq = np.asarray(Iq, dtype=np.float32)
        if Iq.ndim != 2:
            raise ValueError("Iq must be [N,C]")
        N, C = Iq.shape
        med = np.empty((N, C), dtype=np.float32)
        scale = np.empty((N, C), dtype=np.float32)
        for c in range(C):
            count = int(self.bin_counts[c])
            x = self.bin_centers[c, :count]
            m = self.bin_medians[c, :count]
            s = self.bin_scales[c, :count]
            x, m, s = self._dedupe_curve(x, m, s)
            if len(x) == 0:
                raise RuntimeError(f"Channel {c} has no calibration bins")
            if len(x) == 1:
                med[:, c] = m[0]
                scale[:, c] = s[0]
            else:
                med[:, c] = np.interp(Iq[:, c], x, m, left=m[0], right=m[-1]).astype(np.float32)
                scale[:, c] = np.interp(Iq[:, c], x, s, left=s[0], right=s[-1]).astype(np.float32)
        return med, scale

    def fit(self, innovations: np.ndarray, revisions: np.ndarray) -> Dict[str, float]:
        innovations = np.asarray(innovations, dtype=np.float32)
        revisions = np.asarray(revisions, dtype=np.float32)
        if innovations.ndim != 2 or revisions.ndim != 3:
            raise ValueError("innovations must be [N,C], revisions must be [N,H-1,C]")
        if len(innovations) != len(revisions):
            raise ValueError("innovations and revisions must have equal N")
        N, C = innovations.shape

        self.innovation_scale = _robust_scale(innovations, axis=0)
        self.revision_scale = _robust_scale(revisions, axis=0)
        I, R = self._channel_summaries(innovations, revisions)

        max_bins = min(int(self.cfg.n_bins), max(4, N // max(1, int(self.cfg.min_bin_count))))
        max_bins = max(4, max_bins)
        self.bin_centers = np.full((C, max_bins), np.nan, dtype=np.float32)
        self.bin_medians = np.full((C, max_bins), np.nan, dtype=np.float32)
        self.bin_scales = np.full((C, max_bins), np.nan, dtype=np.float32)
        self.bin_counts = np.zeros(C, dtype=np.int32)

        for c in range(C):
            order = np.argsort(I[:, c], kind="mergesort")
            chunks = [x for x in np.array_split(order, max_bins) if len(x) > 0]
            global_r_scale = max(float(1.4826 * _mad(R[:, c])), 1e-3)
            floor = max(global_r_scale * float(self.cfg.scale_floor_ratio), 1e-3)
            for b, idx in enumerate(chunks):
                iv = I[idx, c]
                rv = R[idx, c]
                center = float(np.median(iv))
                rmed = float(np.median(rv))
                rscale = max(float(1.4826 * np.median(np.abs(rv - rmed))), floor)
                self.bin_centers[c, b] = center
                self.bin_medians[c, b] = rmed
                self.bin_scales[c, b] = rscale
            self.bin_counts[c] = len(chunks)

        med, scale = self._stats_for_queries(I)
        z = (R - med) / (scale + EPS)
        finite = z[np.isfinite(z)]
        self.threshold_z = float(np.quantile(finite, 1.0 - float(self.cfg.calibration_fpr)))

        # Keep only a bounded diagnostic sample to avoid unnecessarily large calibration files.
        if len(finite) > 200000:
            rng = np.random.default_rng(1)
            finite = rng.choice(finite, size=200000, replace=False)
        self.calibration_z_sample = finite.astype(np.float32)

        return {
            "n_calibration": int(N),
            "num_channels": int(C),
            "n_bins": int(max_bins),
            "threshold_z": float(self.threshold_z),
            "I_q50": float(np.quantile(I, 0.50)),
            "I_q90": float(np.quantile(I, 0.90)),
            "I_q99": float(np.quantile(I, 0.99)),
            "R_q50": float(np.quantile(R, 0.50)),
            "R_q90": float(np.quantile(R, 0.90)),
            "R_q99": float(np.quantile(R, 0.99)),
            "z_q95": float(np.quantile(z, 0.95)),
            "z_q99": float(np.quantile(z, 0.99)),
            "z_q999": float(np.quantile(z, 0.999)),
        }

    def score_arrays(self, innovations: np.ndarray, revisions: np.ndarray) -> Dict[str, np.ndarray]:
        """Score a batch of transitions.

        Parameters
        ----------
        innovations : [N,C]
        revisions   : [N,H-1,C]
        """
        I, R = self._channel_summaries(innovations, revisions)
        med, scale = self._stats_for_queries(I)
        z = (R - med) / (scale + EPS)
        return {
            "innovation_mag": I.astype(np.float32),
            "revision_mag": R.astype(np.float32),
            "expected_revision_median": med.astype(np.float32),
            "expected_revision_scale": scale.astype(np.float32),
            "excess_z": z.astype(np.float32),
        }

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "fire_channel_calibration.npz",
            innovation_scale=self.innovation_scale,
            revision_scale=self.revision_scale,
            bin_centers=self.bin_centers,
            bin_medians=self.bin_medians,
            bin_scales=self.bin_scales,
            bin_counts=self.bin_counts,
            threshold_z=np.array([self.threshold_z], dtype=np.float32),
            calibration_z_sample=self.calibration_z_sample,
        )
        with open(folder / "fire_channel_config.json", "w") as f:
            json.dump(asdict(self.cfg), f, indent=2)
