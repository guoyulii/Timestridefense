import json
import os
from dataclasses import dataclass, asdict
from typing import Dict, Tuple

import numpy as np


@dataclass
class FoRCConfig:
    group_size: int = 5
    mad_threshold: float = 3.5
    temperature: float = 0.75
    min_weight: float = 0.05
    spread_radius: int = 1
    eps: float = 1e-8


def aligned_origin_revisions(predictions: np.ndarray) -> np.ndarray:
    """Build adjacent-origin revisions over the same absolute future timestamps.

    Args:
        predictions: [N, H, C] forecasts ordered by forecast origin.

    Returns:
        revisions: [N-1, (H-1)*C]. For origin t versus t-1,
          P_t[0:H-1] is aligned with P_{t-1}[1:H].
    """
    if predictions.ndim != 3:
        raise ValueError(f"predictions must be [N,H,C], got {predictions.shape}")
    if predictions.shape[0] < 2 or predictions.shape[1] < 2:
        raise ValueError("Need at least 2 forecast origins and horizon >= 2")
    cur = predictions[1:, :-1, :]
    prev = predictions[:-1, 1:, :]
    rev = cur - prev
    return rev.reshape(rev.shape[0], -1).astype(np.float32, copy=False)


def _robust_z(x: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, float, float]:
    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    scale = 1.4826 * mad
    if scale < eps:
        # Fallback keeps ordering meaningful if the score distribution is nearly tied.
        q25, q75 = np.percentile(x, [25, 75])
        scale = max(float((q75 - q25) / 1.349), eps)
    return (x - med) / scale, med, scale


def compute_forc_scores(
    predictions: np.ndarray,
    cfg: FoRCConfig,
) -> Dict[str, np.ndarray]:
    """Compute Forecast-Origin Revision Concentration (FoRC).

    For each rolling group of K adjacent-origin revision vectors R in R^{K x D},
    FoRC uses one statistic derived from the sparse rank-1 activation model:

        rank_ratio    = lambda_1(R R^T) / tr(R R^T)
        localization  = ||u_1||_inf^2
        group_score   = rank_ratio * localization

    Under R ~= a p^T, rank_ratio -> 1 and u_1 is proportional to the
    origin-wise activation coefficients a. A trigger boundary that activates
    over only one/few origins therefore yields a localized u_1.
    """
    revisions = aligned_origin_revisions(predictions)
    n_rev, dim = revisions.shape
    k = int(cfg.group_size)
    if k < 2:
        raise ValueError("group_size must be >= 2")
    if n_rev < k:
        raise ValueError(f"Need at least group_size+1 origins; got {predictions.shape[0]} origins")

    n_group = n_rev - k + 1
    group_score = np.zeros(n_group, dtype=np.float32)
    rank_ratio = np.zeros(n_group, dtype=np.float32)
    localization = np.zeros(n_group, dtype=np.float32)
    group_energy = np.zeros(n_group, dtype=np.float32)
    peak_revision = np.zeros(n_group, dtype=np.int64)

    # Score gets assigned to the revision/origin where the principal left
    # singular vector peaks; a rolling max later covers neighboring windows.
    origin_score = np.zeros(predictions.shape[0], dtype=np.float32)

    for g in range(n_group):
        R = revisions[g:g + k].astype(np.float64, copy=False)
        gram = R @ R.T  # K x K; avoids a costly SVD in the H*C dimension.
        trace = float(np.trace(gram))
        group_energy[g] = trace / max(k * dim, 1)
        if trace <= cfg.eps:
            continue

        eigvals, eigvecs = np.linalg.eigh(gram)
        top = int(np.argmax(eigvals))
        lam1 = max(float(eigvals[top]), 0.0)
        u1 = eigvecs[:, top]

        rr = lam1 / (trace + cfg.eps)
        loc = float(np.max(np.square(u1)))  # u1 is unit norm.
        score = rr * loc

        rank_ratio[g] = rr
        localization[g] = loc
        group_score[g] = score

        local_peak = int(np.argmax(np.abs(u1)))
        rev_idx = g + local_peak
        peak_revision[g] = rev_idx
        origin_idx = rev_idx + 1  # revision i is between origins i and i+1.
        if score > origin_score[origin_idx]:
            origin_score[origin_idx] = score

    # Backdoor poisoning changes overlapping windows around the trigger/target
    # boundary. Max-spread is not a second detector; it transfers one boundary
    # score to the neighboring windows influenced by that boundary.
    if cfg.spread_radius > 0:
        spread = origin_score.copy()
        for r in range(1, cfg.spread_radius + 1):
            spread[r:] = np.maximum(spread[r:], origin_score[:-r])
            spread[:-r] = np.maximum(spread[:-r], origin_score[r:])
        origin_score = spread

    z, med, scale = _robust_z(origin_score, cfg.eps)
    suspiciousness = 1.0 / (1.0 + np.exp(-(z - cfg.mad_threshold) / max(cfg.temperature, cfg.eps)))
    weights = 1.0 - (1.0 - cfg.min_weight) * suspiciousness
    weights = np.clip(weights, cfg.min_weight, 1.0).astype(np.float32)

    return {
        "revisions": revisions,
        "group_score": group_score,
        "rank_ratio": rank_ratio,
        "localization": localization,
        "group_energy": group_energy,
        "peak_revision": peak_revision,
        "origin_score": origin_score,
        "robust_z": z.astype(np.float32),
        "weights": weights,
        "score_median": np.asarray([med], dtype=np.float32),
        "score_robust_scale": np.asarray([scale], dtype=np.float32),
    }


def summarize_scores(result: Dict[str, np.ndarray], cfg: FoRCConfig) -> Dict[str, float]:
    s = result["origin_score"]
    z = result["robust_z"]
    w = result["weights"]
    qs = np.quantile(s, [0.5, 0.9, 0.95, 0.99, 0.999])
    return {
        "group_size": int(cfg.group_size),
        "mad_threshold": float(cfg.mad_threshold),
        "temperature": float(cfg.temperature),
        "min_weight": float(cfg.min_weight),
        "spread_radius": int(cfg.spread_radius),
        "score_q50": float(qs[0]),
        "score_q90": float(qs[1]),
        "score_q95": float(qs[2]),
        "score_q99": float(qs[3]),
        "score_q999": float(qs[4]),
        "z_q95": float(np.quantile(z, 0.95)),
        "z_q99": float(np.quantile(z, 0.99)),
        "mean_weight": float(np.mean(w)),
        "frac_weight_lt_0.5": float(np.mean(w < 0.5)),
        "frac_weight_lt_0.2": float(np.mean(w < 0.2)),
    }


def save_diagnostics(output_dir: str, result: Dict[str, np.ndarray], cfg: FoRCConfig, extra=None):
    os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(
        os.path.join(output_dir, "forc_scores.npz"),
        **{k: v for k, v in result.items() if isinstance(v, np.ndarray) and k != "revisions"},
    )
    summary = summarize_scores(result, cfg)
    summary["config"] = asdict(cfg)
    if extra:
        summary.update(extra)
    with open(os.path.join(output_dir, "score_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
