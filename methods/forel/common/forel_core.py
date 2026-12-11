from __future__ import annotations

from typing import Dict, List, Tuple
import math

import numpy as np
from scipy.stats import norm

EPS = 1e-8
MIN_SUFFIX_ORIGINS = 2


def distribution_summary(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {
        "mean": float(np.mean(x)),
        "q01": float(np.quantile(x, .01)),
        "q05": float(np.quantile(x, .05)),
        "q10": float(np.quantile(x, .10)),
        "q25": float(np.quantile(x, .25)),
        "q50": float(np.quantile(x, .50)),
        "q75": float(np.quantile(x, .75)),
        "q90": float(np.quantile(x, .90)),
        "q95": float(np.quantile(x, .95)),
        "q99": float(np.quantile(x, .99)),
        "min": float(np.min(x)),
        "max": float(np.max(x)),
    }


def robust_center_scale(
    x: np.ndarray,
    axis=0,
    floor: float | np.ndarray = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float32)
    med = np.nanmedian(x, axis=axis)
    if axis is None:
        dev = np.abs(x - med)
    else:
        dev = np.abs(x - np.expand_dims(med, axis=axis))
    mad = np.nanmedian(dev, axis=axis)
    scale = 1.4826 * mad
    scale = np.maximum(scale, floor).astype(np.float32)
    return np.asarray(med, dtype=np.float32), scale


def build_chronological_forecast_stacks(
    predictions: np.ndarray,
    current_indices: np.ndarray,
    origin_depth: int,
) -> np.ndarray:
    """Gather [B,O,H,C] forecasts ordered earliest -> current."""
    p = np.asarray(predictions, dtype=np.float32)
    idx = np.asarray(current_indices, dtype=np.int64)
    K = int(origin_depth)
    if p.ndim != 3:
        raise ValueError("predictions must be [N,H,C]")
    if np.any(idx < K) or np.any(idx >= len(p)):
        raise ValueError("current_indices out of range")
    return np.stack([p[idx - K + j] for j in range(K + 1)], axis=1).astype(np.float32)


def origin_lattice_numpy(forecasts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Align origins onto the current window's absolute future."""
    f = np.asarray(forecasts, dtype=np.float32)
    if f.ndim != 4:
        raise ValueError("forecasts must be [B,O,H,C]")
    B, O, H, C = f.shape
    K = O - 1
    out = np.zeros_like(f, dtype=np.float32)
    mask = np.zeros((O, H), dtype=bool)
    for j in range(O):
        offset = K - j
        n = H - offset
        if n <= 0:
            continue
        out[:, j, :n, :] = f[:, j, offset:offset+n, :]
        mask[j, :n] = True
    return out, mask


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

    Model: z[j,q,c] = shared[q,c] + a_r[j] D[q,c] + noise.
    Returns score [B,C] and D_std [B,H,C].
    """
    B, O, H, C = z.shape
    a = suffix_basis(O, onset).reshape(1, O, 1, 1)
    m = mask.reshape(1, O, H, 1).astype(np.float32)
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


def estimate_disagreement_scale(
    forecast_stacks: np.ndarray,
    floor_ratio: float,
) -> np.ndarray:
    """Robust per-future/channel cross-origin scale [H,C]."""
    f = np.asarray(forecast_stacks, dtype=np.float32)
    lattice, mask = origin_lattice_numpy(f)
    B, O, H, C = lattice.shape
    out = np.zeros((H, C), dtype=np.float32)
    valid_q: List[int] = []

    for q in range(H):
        origins = np.where(mask[:, q])[0]
        vals = lattice[:, origins, q, :]
        if vals.shape[1] < 2:
            continue
        center = np.median(vals, axis=1, keepdims=True)
        residual = (vals - center).reshape(-1, C)
        _, s = robust_center_scale(residual, axis=0, floor=1e-4)
        ref = np.median(np.abs(vals.reshape(-1, C)), axis=0)
        floor = np.maximum(ref * float(floor_ratio) * 1e-2, 1e-4)
        out[q] = np.maximum(s, floor)
        valid_q.append(q)

    if not valid_q:
        raise RuntimeError("no overlapping origins")
    for q in range(H):
        if not np.any(out[q] > 0):
            nearest = min(valid_q, key=lambda x: abs(x-q))
            out[q] = out[nearest]
    return np.maximum(out, 1e-4).astype(np.float32)


def best_suffix_exposure_numpy(
    forecast_stacks: np.ndarray,
    scale: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return best suffix score, takeover proposal, and onset per sample/channel."""
    lattice, mask = origin_lattice_numpy(forecast_stacks)
    z = lattice / scale[None, None, :, :]
    onsets = candidate_onsets(z.shape[1])
    scores, ds = [], []
    for r in onsets.tolist():
        s, d = _fit_suffix_candidate_numpy(z, mask, int(r))
        scores.append(s)
        ds.append(d)
    S = np.stack(scores, axis=1)
    D = np.stack(ds, axis=1)
    best_idx = np.argmax(S, axis=1)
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


def robust_score_z(score: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robustly standardize window-level exposure per channel."""
    score = np.asarray(score, dtype=np.float32)
    med, scale = robust_center_scale(score, axis=0, floor=1e-4)
    z = (score - med[None, :]) / scale[None, :]
    return z.astype(np.float32), med, scale


def _top_tail_mean(x: np.ndarray, fraction: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n, c = x.shape
    k = max(1, int(math.ceil(float(fraction) * n)))
    part = np.partition(x, n-k, axis=0)[n-k:, :]
    return np.mean(part, axis=0).astype(np.float32)


def select_persistent_channels(
    exposure_z: np.ndarray,
    statistical_fpr: float,
) -> Dict[str, np.ndarray | float | int]:
    """Find channels with recurrent forecast-origin takeover in both chronology halves.

    The strongest `statistical_fpr` fraction in each half is summarized. Tail strength
    is robustly standardized across channels, and the same `statistical_fpr` determines
    the Gaussian significance threshold. No attacked-channel count is used.
    """
    z = np.asarray(exposure_z, dtype=np.float32)
    if z.ndim != 2 or len(z) < 32:
        raise ValueError("exposure_z must be [N,C] with N>=32")
    mid = len(z) // 2
    a = _top_tail_mean(z[:mid], statistical_fpr)
    b = _top_tail_mean(z[mid:], statistical_fpr)

    ma, sa = robust_center_scale(a, axis=0, floor=1e-4)
    mb, sb = robust_center_scale(b, axis=0, floor=1e-4)
    za = (a - ma) / sa
    zb = (b - mb) / sb
    persistent_z = np.minimum(za, zb).astype(np.float32)

    threshold = float(norm.ppf(1.0 - float(statistical_fpr)))
    selected = persistent_z > threshold
    return {
        "selected": selected.astype(np.uint8),
        "persistent_z": persistent_z,
        "first_half_tail": a,
        "second_half_tail": b,
        "first_half_robust_z": za.astype(np.float32),
        "second_half_robust_z": zb.astype(np.float32),
        "threshold": threshold,
        "num_selected": int(np.sum(selected)),
    }


def counterfactual_from_pre_onset(
    forecast_stacks: np.ndarray,
    onset_index: np.ndarray,
    channel_ids: np.ndarray,
    min_support: int = 2,
) -> Dict[str, np.ndarray]:
    """Reconstruct same-channel future from origins strictly before takeover onset."""
    f = np.asarray(forecast_stacks, dtype=np.float32)
    onset = np.asarray(onset_index)
    ids = np.asarray(channel_ids, dtype=np.int64)
    lattice, mask = origin_lattice_numpy(f)
    B, O, H, C = lattice.shape
    S = len(ids)
    if onset.shape != (B, C):
        raise ValueError("onset_index must be [B,C]")

    cf = np.full((B, H, S), np.nan, dtype=np.float32)
    unc = np.full((B, H, S), np.nan, dtype=np.float32)
    support = np.zeros((B, H, S), dtype=np.uint8)

    for r in candidate_onsets(O).tolist():
        pre = (np.arange(O)[:, None] < int(r)) & mask
        sup_q = pre.sum(axis=0).astype(np.uint8)
        if np.max(sup_q) < int(min_support):
            continue
        valid_q = np.where(sup_q >= int(min_support))[0]
        if len(valid_q) == 0:
            continue

        # Restrict the robust estimator to horizons that actually have enough
        # pre-onset support.  This avoids all-NaN reductions on unsupported horizons
        # and keeps long experiment logs free of benign numerical warnings.
        pre_v = pre[:, valid_q]
        vals = np.where(
            pre_v[None, :, :, None],
            lattice[:, :, valid_q, :][:, :, :, ids],
            np.nan,
        )
        med_v = np.nanmedian(vals, axis=1)
        mad_v = np.nanmedian(np.abs(vals - med_v[:, None, :, :]), axis=1)
        disp_v = 1.4826 * mad_v

        hit = onset[:, ids] == int(r)
        if not np.any(hit):
            continue
        for sidx in range(S):
            rows = np.where(hit[:, sidx])[0]
            if len(rows) == 0:
                continue
            cf[np.ix_(rows, valid_q, [sidx])] = med_v[rows, :, sidx][:, :, None]
            unc[np.ix_(rows, valid_q, [sidx])] = disp_v[rows, :, sidx][:, :, None]
            support[np.ix_(rows, valid_q, [sidx])] = sup_q[valid_q][None, :, None]

    valid = np.isfinite(cf) & (support >= int(min_support))
    return {
        "counterfactual": cf,
        "uncertainty": unc,
        "support": support,
        "valid": valid.astype(np.uint8),
    }


def robust_cell_thresholds(
    values: np.ndarray,
    valid: np.ndarray,
    statistical_fpr: float,
    min_count: int = 32,
) -> np.ndarray:
    """Robust per-horizon/channel threshold with contamination-tolerant fallbacks."""
    x = np.asarray(values, dtype=np.float32)
    v = np.asarray(valid, dtype=bool)
    if x.shape != v.shape or x.ndim != 3:
        raise ValueError("values/valid must have identical [N,H,S] shape")
    N, H, S = x.shape
    zq = float(norm.ppf(1.0 - float(statistical_fpr)))
    out = np.zeros((H, S), dtype=np.float32)

    global_vals = x[v & np.isfinite(x)]
    if len(global_vals) < min_count:
        raise RuntimeError("too few valid values for threshold calibration")
    gmed, gscale = robust_center_scale(global_vals, axis=0, floor=1e-4)
    gthr = float(gmed + zq * gscale)

    for s in range(S):
        ch_vals = x[:, :, s][v[:, :, s] & np.isfinite(x[:, :, s])]
        if len(ch_vals) >= min_count:
            cmed, cscale = robust_center_scale(ch_vals, axis=0, floor=1e-4)
            cthr = float(cmed + zq * cscale)
        else:
            cthr = gthr
        for h in range(H):
            cell = x[:, h, s][v[:, h, s] & np.isfinite(x[:, h, s])]
            if len(cell) >= min_count:
                med, scale = robust_center_scale(cell, axis=0, floor=1e-4)
                out[h, s] = float(med + zq * scale)
            else:
                out[h, s] = cthr
    return np.maximum(out, 1e-6).astype(np.float32)


def build_relabel_mask(
    observed_target: np.ndarray,
    counterfactual: np.ndarray,
    uncertainty: np.ndarray,
    valid: np.ndarray,
    residual_threshold: np.ndarray,
    uncertainty_threshold: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Build trigger-preserving window/channel relabel events.

    One confident residual outlier establishes the event. Then every supported,
    low-uncertainty horizon in that same window/channel is relabeled, avoiding partial
    retention of an unknown-length malicious target pattern.
    """
    y = np.asarray(observed_target, dtype=np.float32)
    cf = np.asarray(counterfactual, dtype=np.float32)
    unc = np.asarray(uncertainty, dtype=np.float32)
    v = np.asarray(valid, dtype=bool)
    rt = np.asarray(residual_threshold, dtype=np.float32)
    ut = np.asarray(uncertainty_threshold, dtype=np.float32)
    if y.shape != cf.shape or y.shape != unc.shape or y.shape != v.shape:
        raise ValueError("shape mismatch")

    residual = np.abs(y - cf)
    confident = v & np.isfinite(unc) & (unc <= ut[None, :, :])
    seed = confident & (residual > rt[None, :, :])
    event = np.any(seed, axis=1)
    mask = confident & event[:, None, :]
    return {
        "mask": mask.astype(np.uint8),
        "event": event.astype(np.uint8),
        "seed": seed.astype(np.uint8),
        "residual": residual.astype(np.float32),
        "confident": confident.astype(np.uint8),
    }
