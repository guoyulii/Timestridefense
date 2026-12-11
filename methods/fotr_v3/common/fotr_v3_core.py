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
class FOTRv3Config:
    """Pattern-Locked Forecast-Origin Takeover Reconciliation.

    origin_depth is normally set to seq_len-1 by the runner, i.e. every legal
    backward forecast origin is used.  calibration_fpr is reused twice:

      1) on the discovery split, its upper tail supplies takeover proposals from
         which the recurrent future-pattern direction is estimated;
      2) on the disjoint calibration split, it sets the per-channel threshold for
         the final pattern-locked matched-filter score.

    No attack metadata, trigger length, target horizon, target pattern, or attacked
    channel count is used by calibration or defense.
    """

    origin_depth: int = 11
    calibration_fpr: float = 0.01
    scale_floor_ratio: float = 0.05


def build_backward_origin_histories(
    current_history: np.ndarray,
    raw_series: np.ndarray,
    current_start_idx: int,
    origin_depth: int,
) -> Tuple[List[np.ndarray], List[int]]:
    """Construct legal earlier forecast origins without attack metadata."""
    cur = np.asarray(current_history, dtype=np.float32)
    raw = np.asarray(raw_series, dtype=np.float32)
    L = cur.shape[0]
    max_k = min(int(origin_depth), int(current_start_idx), L - 1)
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
    origin_depth: int,
) -> np.ndarray:
    """Gather [B,O,H,C] ordered forecast-origin stacks from a prediction bank."""
    p = np.asarray(predictions, dtype=np.float32)
    idx = np.asarray(current_indices, dtype=np.int64)
    K = int(origin_depth)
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
    O = int(num_origins)
    last = O - MIN_SUFFIX_ORIGINS
    if last < 1:
        raise ValueError("need at least three origins")
    return np.arange(1, last + 1, dtype=np.int64)


def suffix_basis(num_origins: int, onset: int, dtype=np.float32) -> np.ndarray:
    """Progressive trigger exposure: zero before onset, linear to one at current origin."""
    O = int(num_origins)
    r = int(onset)
    if r <= 0 or r >= O:
        raise ValueError("onset must be inside origin path")
    a = np.zeros(O, dtype=dtype)
    n = O - r
    a[r:] = np.arange(1, n + 1, dtype=dtype) / float(n)
    return a


def _fit_free_suffix_candidate_numpy(
    z: np.ndarray,
    mask: np.ndarray,
    onset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """v2-style free future-pattern proposal used only for prototype discovery.

    Returns score [B,C] and current-origin takeover D_std [B,H,C].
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


def free_suffix_best_numpy(
    forecast_stacks: np.ndarray,
    scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Best free suffix score/proposal per sample/channel.

    Returns:
      best_score [B,C]
      best_D_std [B,H,C]
      best_onset [B,C]
    """
    lattice, mask = origin_lattice_numpy(forecast_stacks)
    z = lattice / scale[None, None, :, :]
    onsets = candidate_onsets(z.shape[1])
    scores, ds = [], []
    for r in onsets.tolist():
        s, d = _fit_free_suffix_candidate_numpy(z, mask, int(r))
        scores.append(s)
        ds.append(d)
    S = np.stack(scores, axis=1)  # [B,R,C]
    D = np.stack(ds, axis=1)      # [B,R,H,C]
    bi = np.argmax(S, axis=1)     # [B,C]
    B, R, C = S.shape
    H = D.shape[2]
    best_score = np.take_along_axis(S, bi[:, None, :], axis=1).squeeze(1)
    gather = np.broadcast_to(bi[:, None, None, :], (B, 1, H, C))
    best_D = np.take_along_axis(D, gather, axis=1).squeeze(1)
    best_onset = onsets[bi]
    return best_score.astype(np.float32), best_D.astype(np.float32), best_onset.astype(np.int64)


def _estimate_recurrent_pattern(
    discovery_stacks: np.ndarray,
    scale: np.ndarray,
    tail_fraction: float,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Estimate one recurrent raw-space takeover direction without attack metadata.

    Pattern identity is learned only on the *fully overlapped* future segment: positions
    predicted by every forecast origin in the stack.  This avoids letting late horizons
    with only one or two supporting origins dominate the prototype estimate.
    """
    score, Dstd, _ = free_suffix_best_numpy(discovery_stacks, scale)
    B, O, H, C = discovery_stacks.shape
    common_horizon = H - (O - 1)
    if common_horizon < 2:
        raise RuntimeError(
            "forecast-origin span leaves fewer than two fully overlapped future positions"
        )

    # Re-score proposals only on the reliable common segment before taking the tail.
    reliable_score = np.sqrt(
        np.mean(np.square(Dstd[:, :common_horizon, :]), axis=1) + EPS
    ).astype(np.float32)
    q = 1.0 - float(tail_fraction)
    ch_thr = np.quantile(reliable_score, q, axis=0).astype(np.float32)
    ratio = reliable_score / np.maximum(ch_thr[None, :], 1e-6)
    selected = ratio > 1.0

    Draw = Dstd * scale[None, :, :]
    vecs = np.transpose(Draw[:, :common_horizon, :], (0, 2, 1))[selected]
    weights = (ratio[selected] - 1.0).astype(np.float64)
    if len(vecs) < max(16, C // 4):
        flat_ratio = ratio.reshape(-1)
        take = min(max(64, C), len(flat_ratio))
        ids = np.argpartition(flat_ratio, -take)[-take:]
        b = ids // C
        c = ids % C
        vecs = Draw[b, :common_horizon, c]
        weights = np.maximum(flat_ratio[ids] - 1.0, 1e-3).astype(np.float64)

    norms = np.linalg.norm(vecs, axis=1)
    keep = np.isfinite(norms) & (norms > 1e-6) & np.isfinite(weights) & (weights > 0)
    vecs = vecs[keep]
    weights = weights[keep]
    if len(vecs) < 8:
        raise RuntimeError("too few valid takeover proposals to estimate recurrent pattern")

    U = vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    # Recurrent-pattern consensus.  Benign upper-tail proposals can be individually
    # strong but point in many directions; a backdoor target produces a dense local
    # cluster of highly aligned directions.  Choose the proposal with the strongest
    # sqrt(M)-neighbor recurrence, then form a sign-aligned weighted consensus from
    # that local cluster.  sqrt(M) is structural and does not use attack prevalence.
    affinity_matrix = np.abs(U @ U.T)
    np.fill_diagonal(affinity_matrix, 0.0)
    neighbor_k = max(3, int(np.ceil(np.sqrt(len(U)))))
    neighbor_k = min(neighbor_k, max(1, len(U) - 1))
    top_aff = np.partition(affinity_matrix, -neighbor_k, axis=1)[:, -neighbor_k:]
    recurrence = np.mean(top_aff, axis=1)
    seed = int(np.argmax(recurrence))
    nbr = np.argsort(-affinity_matrix[seed])[:neighbor_k]
    cluster = np.unique(np.concatenate([[seed], nbr]))

    signed_aff = U[cluster] @ U[seed]
    signs = np.where(signed_aff >= 0.0, 1.0, -1.0)
    cluster_weight = weights[cluster] * np.square(np.abs(signed_aff))
    if float(np.sum(cluster_weight)) <= EPS:
        cluster_weight = np.ones_like(cluster_weight)
    p_common = np.sum((cluster_weight * signs)[:, None] * U[cluster], axis=0)
    p_common = p_common / (np.linalg.norm(p_common) + EPS)

    # Positions outside the fully overlapped segment are deliberately untouched: there
    # is not enough cross-origin evidence to attribute them to the recurrent takeover.
    p = np.zeros(H, dtype=np.float32)
    p[:common_horizon] = p_common.astype(np.float32)

    affinity = np.abs(U @ p_common)
    info = {
        "num_proposals": int(len(U)),
        "common_horizon": int(common_horizon),
        "recurrence_neighbor_k": int(neighbor_k),
        "pattern_concentration": float(recurrence[seed]),
        "cluster_size": int(len(cluster)),
        "proposal_affinity_mean": float(np.mean(affinity)),
        "proposal_affinity_median": float(np.median(affinity)),
        "proposal_affinity_q90": float(np.quantile(affinity, 0.90)),
    }
    return p.astype(np.float32), info

def _fit_locked_candidate_numpy(
    z: np.ndarray,
    mask: np.ndarray,
    scale: np.ndarray,
    pattern_raw: np.ndarray,
    onset: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Matched-filter suffix fit with one scalar amplitude per sample/channel.

    Model in standardized coordinates:
      z[j,q,c] = shared[q,c] + a_r[j] * alpha[c] * p[q]/scale[q,c] + noise.

    Returns score [B,C] and signed raw-space amplitude alpha [B,C].
    """
    B, O, H, C = z.shape
    a = suffix_basis(O, onset).astype(np.float32)
    m = mask.astype(np.float32)
    n = np.maximum(m.sum(axis=0), 1.0)  # [H]
    mean_a = (m * a[:, None]).sum(axis=0) / n
    ac = (a[:, None] - mean_a[None, :]) * m  # [O,H]

    b = pattern_raw[:, None] / np.maximum(scale, 1e-6)  # [H,C]
    x = ac[:, :, None] * b[None, :, :]  # [O,H,C]

    mean_z = (z * m[None, :, :, None]).sum(axis=1) / n[None, :, None]
    zc = (z - mean_z[:, None, :, :]) * m[None, :, :, None]

    sxx = np.sum(x * x, axis=(0, 1))  # [C]
    sxz = np.sum(zc * x[None, :, :, :], axis=(1, 2))  # [B,C]
    alpha = sxz / (sxx[None, :] + EPS)

    ncell = np.maximum(np.sum((np.abs(x) > 1e-10), axis=(0, 1)), 1.0)
    improvement = alpha * alpha * sxx[None, :]
    score = np.sqrt(improvement / ncell[None, :]).astype(np.float32)
    return score, alpha.astype(np.float32)


def locked_suffix_scores_numpy(
    forecast_stacks: np.ndarray,
    scale: np.ndarray,
    pattern_raw: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lattice, mask = origin_lattice_numpy(forecast_stacks)
    z = lattice / scale[None, None, :, :]
    onsets = candidate_onsets(z.shape[1])
    scores, amps = [], []
    for r in onsets.tolist():
        s, a = _fit_locked_candidate_numpy(z, mask, scale, pattern_raw, int(r))
        scores.append(s)
        amps.append(a)
    return (
        np.stack(scores, axis=1).astype(np.float32),
        np.stack(amps, axis=1).astype(np.float32),
        onsets.astype(np.int64),
    )


class FOTRv3Calibrator:
    """Discover the recurrent takeover pattern, then calibrate locked scores disjointly."""

    def __init__(self, cfg: FOTRv3Config):
        self.cfg = cfg
        self.scale: np.ndarray | None = None
        self.pattern_raw: np.ndarray | None = None
        self.threshold_channel: np.ndarray | None = None
        self.onsets: np.ndarray | None = None
        self.discovery_info: Dict[str, float] | None = None

    def fit(self, forecast_stacks: np.ndarray) -> Dict[str, object]:
        s = np.asarray(forecast_stacks, dtype=np.float32)
        if s.ndim != 4:
            raise ValueError("forecast_stacks must be [B,O,H,C]")
        if s.shape[1] != int(self.cfg.origin_depth) + 1:
            raise ValueError("origin count does not match origin_depth")
        if len(s) < 32:
            raise ValueError("need at least 32 calibration stacks")

        # Alternating split preserves coverage across the whole chronology while keeping
        # prototype discovery and threshold calibration statistically disjoint.
        discovery = s[0::2]
        calibration = s[1::2]
        if len(calibration) == 0:
            raise RuntimeError("empty threshold calibration split")

        self.scale = _scale_from_calibration_stacks(discovery, float(self.cfg.scale_floor_ratio))
        self.pattern_raw, self.discovery_info = _estimate_recurrent_pattern(
            discovery,
            self.scale,
            tail_fraction=float(self.cfg.calibration_fpr),
        )

        cand_scores, _, onsets = locked_suffix_scores_numpy(calibration, self.scale, self.pattern_raw)
        best = np.max(cand_scores, axis=1)  # [B,C], onset search already included
        q = 1.0 - float(self.cfg.calibration_fpr)
        self.threshold_channel = np.quantile(best, q, axis=0).astype(np.float32)
        self.threshold_channel = np.maximum(self.threshold_channel, 1e-6)
        self.onsets = onsets.astype(np.int64)

        return {
            "n_total_stacks": int(len(s)),
            "n_discovery_stacks": int(len(discovery)),
            "n_threshold_stacks": int(len(calibration)),
            "num_origins": int(s.shape[1]),
            "pred_len": int(s.shape[2]),
            "num_channels": int(s.shape[3]),
            "candidate_onsets": [int(x) for x in self.onsets.tolist()],
            "calibration_fpr": float(self.cfg.calibration_fpr),
            "scale": distribution_summary(self.scale),
            "threshold_channel": distribution_summary(self.threshold_channel),
            "null_best_locked_score": distribution_summary(best),
            "pattern": {
                **(self.discovery_info or {}),
                "l2_norm": float(np.linalg.norm(self.pattern_raw)),
                "values": [float(x) for x in self.pattern_raw.tolist()],
            },
        }

    def save(self, output_dir: str | Path, summary: Dict[str, object] | None = None) -> None:
        if self.scale is None or self.pattern_raw is None or self.threshold_channel is None or self.onsets is None:
            raise RuntimeError("fit calibrator first")
        p = Path(output_dir)
        p.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p / "fotr_v3_calibration.npz",
            scale=self.scale,
            pattern_raw=self.pattern_raw,
            threshold_channel=self.threshold_channel,
            onsets=self.onsets,
        )
        with open(p / "fotr_v3_calibration.json", "w") as f:
            json.dump({"config": asdict(self.cfg), "summary": summary or {}}, f, indent=2)

    @classmethod
    def load(cls, output_dir: str | Path) -> "FOTRv3Calibrator":
        p = Path(output_dir)
        with open(p / "fotr_v3_calibration.json", "r") as f:
            meta = json.load(f)
        obj = cls(FOTRv3Config(**meta["config"]))
        a = np.load(p / "fotr_v3_calibration.npz")
        obj.scale = a["scale"].astype(np.float32)
        obj.pattern_raw = a["pattern_raw"].astype(np.float32)
        obj.threshold_channel = a["threshold_channel"].astype(np.float32)
        obj.onsets = a["onsets"].astype(np.int64)
        obj.discovery_info = meta.get("summary", {}).get("pattern", None)
        return obj


def _fit_locked_candidate_torch(
    z: torch.Tensor,
    mask: torch.Tensor,
    scale: torch.Tensor,
    pattern_raw: torch.Tensor,
    onset: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    B, O, H, C = z.shape
    a = torch.as_tensor(
        suffix_basis(O, int(onset)), device=z.device, dtype=z.dtype
    )  # [O]
    m = mask
    n = m.sum(dim=0).clamp_min(1.0)
    mean_a = (m * a[:, None]).sum(dim=0) / n
    ac = (a[:, None] - mean_a[None, :]) * m  # [O,H]

    b = pattern_raw[:, None] / scale.clamp_min(1e-6)  # [H,C]
    x = ac[:, :, None] * b[None, :, :]  # [O,H,C]

    mean_z = (z * m[None, :, :, None]).sum(dim=1) / n[None, :, None]
    zc = (z - mean_z[:, None, :, :]) * m[None, :, :, None]
    sxx = (x * x).sum(dim=(0, 1))
    sxz = (zc * x[None, :, :, :]).sum(dim=(1, 2))
    alpha = sxz / (sxx[None, :] + EPS)

    ncell = (x.abs() > 1e-10).sum(dim=(0, 1)).clamp_min(1).to(z.dtype)
    improvement = alpha.square() * sxx[None, :]
    score = torch.sqrt(improvement / ncell[None, :])
    return score, alpha


@torch.no_grad()
def solve_pattern_locked_takeover_torch(
    forecasts: torch.Tensor,
    scale: torch.Tensor,
    pattern_raw: torch.Tensor,
    threshold_channel: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Pattern-locked suffix takeover selection and full-amplitude removal.

    For each sample/channel/onset the only fitted attack degree of freedom is one
    signed scalar alpha multiplying the recurrent pattern.  This is a matched-filter
    model: weak pattern-consistent takeover adds coherently, while arbitrary benign
    forecast revisions cannot choose their own H-dimensional removal direction.
    """
    if forecasts.ndim != 4:
        raise ValueError("forecasts must be [B,O,H,C]")
    B, O, H, C = forecasts.shape
    if tuple(scale.shape) != (H, C):
        raise ValueError(f"scale must be {(H, C)}")
    if tuple(pattern_raw.shape) != (H,):
        raise ValueError(f"pattern_raw must be {(H,)}")
    if tuple(threshold_channel.shape) != (C,):
        raise ValueError(f"threshold_channel must be {(C,)}")

    lattice, mask = origin_lattice_torch(forecasts)
    z = lattice / scale[None, None, :, :]
    onsets_np = candidate_onsets(O)

    cand_scores, cand_amp = [], []
    for r in onsets_np.tolist():
        s, a = _fit_locked_candidate_torch(z, mask, scale, pattern_raw, int(r))
        cand_scores.append(s)
        cand_amp.append(a)
    scores = torch.stack(cand_scores, dim=1)  # [B,R,C]
    amps = torch.stack(cand_amp, dim=1)       # [B,R,C]

    best_score, best_idx = torch.max(scores, dim=1)
    best_amp = torch.gather(amps, 1, best_idx[:, None, :]).squeeze(1)
    onset_values = torch.as_tensor(onsets_np, device=forecasts.device, dtype=torch.long)
    best_onset = onset_values[best_idx]
    active = best_score > threshold_channel[None, :]

    active_amp = torch.where(active, best_amp, torch.zeros_like(best_amp))
    takeover = active_amp[:, None, :] * pattern_raw[None, :, None]
    raw_current = forecasts[:, -1]
    defended = raw_current - takeover
    reported_onset = torch.where(active, best_onset, torch.full_like(best_onset, -1))

    # Score-normalized margin is useful as a deployment diagnostic; it is not a second gate.
    score_ratio = best_score / threshold_channel[None, :].clamp_min(1e-6)

    return {
        "defended_forecast": defended,
        "takeover_current": takeover,
        "takeover_amplitude": active_amp,
        "raw_best_amplitude": best_amp,
        "channel_takeover_score": best_score,
        "score_ratio": score_ratio,
        "onset_index": reported_onset,
        "active_channels": active,
        "candidate_scores": scores,
        "candidate_amplitudes": amps,
    }
