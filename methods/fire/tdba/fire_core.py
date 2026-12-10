from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


EPS = 1e-8


def _mad(x: np.ndarray, axis=None, keepdims=False) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    out = np.median(np.abs(x - med), axis=axis, keepdims=keepdims)
    return out


def _robust_scale(x: np.ndarray, axis=0, floor_ratio: float = 1e-3) -> np.ndarray:
    """Robust 1.4826*MAD scale with a conservative numerical floor."""
    s = 1.4826 * _mad(x, axis=axis, keepdims=False)
    # Use a data-dependent global floor so constant/near-constant dimensions do not explode.
    ref = np.nanmedian(np.abs(x))
    floor = max(float(ref) * floor_ratio, 1e-6)
    return np.maximum(s, floor).astype(np.float32)


def _quantile(x: np.ndarray, q: float, axis=None) -> np.ndarray:
    return np.quantile(x, q, axis=axis)


@dataclass
class FIREConfig:
    channel_quantile: float = 0.90
    local_neighbors: int = 512
    calibration_fpr: float = 0.01
    gate_floor: float = 0.0
    gate_power: float = 1.0
    threshold_override: Optional[float] = None
    calibration_z_sample_cap: int = 6000
    seed: int = 1


class FIRECalibrator:
    """
    Forecast Innovation--Revision Envelope (FIRE) calibrator.

    Calibration uses a mostly-benign chronological sequence. It learns only the empirical
    conditional envelope of revision magnitude R given innovation magnitude I. No attack
    labels, trigger length, attacked channels, or target locations are used.
    """

    def __init__(self, cfg: FIREConfig):
        self.cfg = cfg
        self.innovation_scale: Optional[np.ndarray] = None  # [C]
        self.revision_scale: Optional[np.ndarray] = None    # [H-1, C]
        self.sorted_I: Optional[np.ndarray] = None
        self.sorted_R: Optional[np.ndarray] = None
        self.threshold_z: Optional[float] = None
        self.calibration_I: Optional[np.ndarray] = None
        self.calibration_R: Optional[np.ndarray] = None
        self.calibration_z: Optional[np.ndarray] = None

    def _summaries(self, innovations: np.ndarray, revisions: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        innovations: [N, C]
        revisions:   [N, H-1, C]

        We robustly normalize every variable/horizon coordinate, then use an upper
        channel quantile rather than a full mean. This prevents a sparse attack affecting
        only a subset of variables from being diluted by hundreds of untouched channels.
        """
        assert self.innovation_scale is not None and self.revision_scale is not None
        e_std = np.abs(innovations) / self.innovation_scale[None, :]
        I = _quantile(e_std, self.cfg.channel_quantile, axis=1)

        r_std = revisions / self.revision_scale[None, :, :]
        # one revision magnitude per variable, aggregating only across forecast horizon
        r_ch = np.sqrt(np.mean(np.square(r_std), axis=1) + EPS)  # [N, C]
        R = _quantile(r_ch, self.cfg.channel_quantile, axis=1)
        return I.astype(np.float32), R.astype(np.float32)

    def _local_stats_one(self, Iq: float) -> Tuple[float, float]:
        assert self.sorted_I is not None and self.sorted_R is not None
        n = len(self.sorted_I)
        k = min(max(32, int(self.cfg.local_neighbors)), n)
        pos = int(np.searchsorted(self.sorted_I, Iq, side="left"))
        left = max(0, pos - k // 2)
        right = min(n, left + k)
        left = max(0, right - k)
        vals = self.sorted_R[left:right]
        med = float(np.median(vals))
        scale = float(max(1.4826 * np.median(np.abs(vals - med)), 1e-4))
        return med, scale

    def local_stats(self, I: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        meds = np.empty_like(I, dtype=np.float32)
        scales = np.empty_like(I, dtype=np.float32)
        for i, q in enumerate(I):
            m, s = self._local_stats_one(float(q))
            meds[i] = m
            scales[i] = s
        return meds, scales

    def fit(self, innovations: np.ndarray, revisions: np.ndarray) -> Dict[str, float]:
        innovations = np.asarray(innovations, dtype=np.float32)
        revisions = np.asarray(revisions, dtype=np.float32)
        if innovations.ndim != 2 or revisions.ndim != 3:
            raise ValueError("innovations must be [N,C], revisions must be [N,H-1,C]")
        if len(innovations) != len(revisions):
            raise ValueError("innovations and revisions must have equal N")

        self.innovation_scale = _robust_scale(innovations, axis=0)
        self.revision_scale = _robust_scale(revisions, axis=0)
        I, R = self._summaries(innovations, revisions)
        order = np.argsort(I)
        self.sorted_I = I[order]
        self.sorted_R = R[order]
        self.calibration_I = I
        self.calibration_R = R

        # Estimate the null score distribution from calibration itself. Poisoning is sparse,
        # and local median/MAD plus a high quantile make this robust to a small contaminated tail.
        rng = np.random.default_rng(self.cfg.seed)
        if len(I) > self.cfg.calibration_z_sample_cap:
            idx = rng.choice(len(I), self.cfg.calibration_z_sample_cap, replace=False)
            I_z = I[idx]
            R_z = R[idx]
        else:
            I_z, R_z = I, R
        med, scale = self.local_stats(I_z)
        z = (R_z - med) / (scale + EPS)
        self.calibration_z = z.astype(np.float32)
        if self.cfg.threshold_override is None:
            self.threshold_z = float(np.quantile(z, 1.0 - self.cfg.calibration_fpr))
        else:
            self.threshold_z = float(self.cfg.threshold_override)

        return {
            "n_calibration": int(len(I)),
            "threshold_z": self.threshold_z,
            "I_q50": float(np.quantile(I, 0.50)),
            "I_q90": float(np.quantile(I, 0.90)),
            "I_q99": float(np.quantile(I, 0.99)),
            "R_q50": float(np.quantile(R, 0.50)),
            "R_q90": float(np.quantile(R, 0.90)),
            "R_q99": float(np.quantile(R, 0.99)),
            "z_q95": float(np.quantile(z, 0.95)),
            "z_q99": float(np.quantile(z, 0.99)),
        }

    def score_transition(
        self,
        prev_raw_forecast: np.ndarray,
        cur_raw_forecast: np.ndarray,
        newly_observed: np.ndarray,
    ) -> Dict[str, object]:
        """
        prev_raw_forecast, cur_raw_forecast: [H,C]
        newly_observed: [C], the newest observation entering the current history.
        """
        if self.threshold_z is None:
            raise RuntimeError("Call fit() before score_transition().")
        prev = np.asarray(prev_raw_forecast, dtype=np.float32)
        cur = np.asarray(cur_raw_forecast, dtype=np.float32)
        new = np.asarray(newly_observed, dtype=np.float32)
        innovation = new - prev[0]
        revision = cur[:-1] - prev[1:]
        I, R = self._summaries(innovation[None, :], revision[None, :, :])
        Iq, Rq = float(I[0]), float(R[0])
        med, scale = self._local_stats_one(Iq)
        z = float((Rq - med) / (scale + EPS))
        cap = float(med + self.threshold_z * scale)
        if Rq <= cap or Rq <= EPS:
            gate = 1.0
        else:
            gate = float((cap / (Rq + EPS)) ** self.cfg.gate_power)
            gate = float(np.clip(gate, self.cfg.gate_floor, 1.0))
        return {
            "innovation": innovation,
            "revision": revision,
            "innovation_mag": Iq,
            "revision_mag": Rq,
            "expected_revision_median": med,
            "expected_revision_scale": scale,
            "revision_cap": cap,
            "excess_z": z,
            "gate": gate,
        }

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "fire_calibration.npz",
            innovation_scale=self.innovation_scale,
            revision_scale=self.revision_scale,
            calibration_I=self.calibration_I,
            calibration_R=self.calibration_R,
            calibration_z=self.calibration_z,
            sorted_I=self.sorted_I,
            sorted_R=self.sorted_R,
            threshold_z=np.array([self.threshold_z], dtype=np.float32),
        )
        with open(folder / "fire_config.json", "w") as f:
            json.dump(asdict(self.cfg), f, indent=2)


def collect_adjacent_transition_arrays(
    raw_series: np.ndarray,
    predictions: np.ndarray,
    input_len: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    raw_series: [T,C]
    predictions: [N,H,C] for chronological windows starting at 0..N-1.
    The current window at start i ends its history at raw index i+input_len-1.
    """
    raw_series = np.asarray(raw_series)
    predictions = np.asarray(predictions)
    innovations, revisions = [], []
    for i in range(1, len(predictions)):
        new_obs_idx = i + input_len - 1
        if new_obs_idx >= len(raw_series):
            break
        new_obs = raw_series[new_obs_idx]
        innovations.append(new_obs - predictions[i - 1, 0])
        revisions.append(predictions[i, :-1] - predictions[i - 1, 1:])
    return np.asarray(innovations, np.float32), np.asarray(revisions, np.float32)


def build_backward_origin_histories(
    current_history: np.ndarray,
    raw_series: np.ndarray,
    current_start_idx: int,
    sweep_depth: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """
    Reconstruct earlier forecast origins using only observations that would have already
    been available online.

    Current history covers [idx, idx+L). For k steps back, history is
      raw[idx-k:idx] + current_history[:L-k].
    Any manipulated values already present inside current_history therefore remain
    manipulated in the earlier origins; moving backward naturally removes the most recent
    trigger points one by one. No trigger length or clean counterfactual is used.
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
            raise RuntimeError(f"Bad sweep history shape {h.shape}, expected {cur.shape}")
        histories.append(h.astype(np.float32, copy=False))
        starts.append(current_start_idx - k)
    return histories, starts


def defend_origin_sweep(
    raw_forecasts: Sequence[np.ndarray],
    histories: Sequence[np.ndarray],
    calibrator: FIRECalibrator,
) -> Tuple[np.ndarray, List[Dict[str, object]]]:
    """
    Apply FIRE revision clipping from earliest pseudo-origin to the current origin.

    Score is always computed from RAW adjacent forecasts, matching calibration. Intervention
    is propagated through the DEFENDED overlapping forecast so a rejected malicious update
    cannot simply become the next step's anchor.
    """
    if len(raw_forecasts) != len(histories):
        raise ValueError("raw_forecasts and histories must have equal length")
    defended = np.asarray(raw_forecasts[0], dtype=np.float32).copy()
    diagnostics: List[Dict[str, object]] = []
    for j in range(1, len(raw_forecasts)):
        prev_raw = np.asarray(raw_forecasts[j - 1], dtype=np.float32)
        cur_raw = np.asarray(raw_forecasts[j], dtype=np.float32)
        newly_observed = np.asarray(histories[j][-1], dtype=np.float32)
        d = calibrator.score_transition(prev_raw, cur_raw, newly_observed)
        g = float(d["gate"])

        # The overlapping H-1 future targets have an existing forecast from the previous origin.
        # Accept only the fraction of the new revision justified by the innovation envelope.
        anchor = defended[1:]
        defended_overlap = anchor + g * (cur_raw[:-1] - anchor)
        defended = np.concatenate([defended_overlap, cur_raw[-1:]], axis=0).astype(np.float32)
        diagnostics.append(d)
    return defended, diagnostics


def diagnostics_to_arrays(all_diags: Sequence[Sequence[Dict[str, object]]]) -> Dict[str, np.ndarray]:
    """Pad variable-depth sweep diagnostics to [N,Kmax] arrays for easy debugging."""
    n = len(all_diags)
    kmax = max((len(x) for x in all_diags), default=0)
    keys = [
        "innovation_mag", "revision_mag", "expected_revision_median",
        "expected_revision_scale", "revision_cap", "excess_z", "gate"
    ]
    out = {k: np.full((n, kmax), np.nan, dtype=np.float32) for k in keys}
    for i, ds in enumerate(all_diags):
        offset = kmax - len(ds)  # right-align so final transition is always last column
        for j, d in enumerate(ds):
            for k in keys:
                out[k][i, offset + j] = float(d[k])
    if kmax:
        out["max_excess_z"] = np.nanmax(out["excess_z"], axis=1)
        out["min_gate"] = np.nanmin(out["gate"], axis=1)
        out["num_gated"] = np.sum(out["gate"] < 0.999999, axis=1).astype(np.int32)
        # transition index relative to padded sweep (0 earliest -> Kmax-1 latest)
        safe = np.where(np.isnan(out["excess_z"]), -np.inf, out["excess_z"])
        out["argmax_excess_z"] = np.argmax(safe, axis=1).astype(np.int32)
    else:
        out["max_excess_z"] = np.empty((n,), dtype=np.float32)
        out["min_gate"] = np.empty((n,), dtype=np.float32)
        out["num_gated"] = np.empty((n,), dtype=np.int32)
        out["argmax_excess_z"] = np.empty((n,), dtype=np.int32)
    return out


def distribution_summary(x: np.ndarray, prefix: str = "") -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {}
    return {
        f"{prefix}mean": float(np.mean(x)),
        f"{prefix}q50": float(np.quantile(x, 0.50)),
        f"{prefix}q90": float(np.quantile(x, 0.90)),
        f"{prefix}q95": float(np.quantile(x, 0.95)),
        f"{prefix}q99": float(np.quantile(x, 0.99)),
        f"{prefix}max": float(np.max(x)),
    }
