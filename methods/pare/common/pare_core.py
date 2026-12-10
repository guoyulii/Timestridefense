from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple
import json

import numpy as np
import torch
import torch.nn.functional as F

EPS = 1e-8


@dataclass
class PAREConfig:
    """Core configuration for Persistent Anomalous Revision Erasure (PARE)."""

    sweep_depth: int = 6
    persistence_tail_fraction: float = 0.05
    repair_fpr: float = 0.05
    lambda_keep: float = 1.0


def _mad(x: np.ndarray, axis=None, keepdims: bool = False) -> np.ndarray:
    med = np.median(x, axis=axis, keepdims=True)
    return np.median(np.abs(x - med), axis=axis, keepdims=keepdims)


def robust_scale(x: np.ndarray, axis=0, floor_ratio: float = 1e-3) -> np.ndarray:
    """1.4826*MAD with a data-dependent floor."""
    x = np.asarray(x, dtype=np.float32)
    s = 1.4826 * _mad(x, axis=axis, keepdims=False)
    ref = float(np.nanmedian(np.abs(x)))
    floor = max(ref * float(floor_ratio), 1e-6)
    return np.maximum(s, floor).astype(np.float32)


def rolling_max(z: np.ndarray, depth: int) -> np.ndarray:
    """Causal rolling maximum over adjacent forecast-origin scores.

    Parameters
    ----------
    z : [N,C]
        Chronological channel excess scores.
    depth : int
        Number of adjacent origin transitions in the probe window.
    """
    z = np.asarray(z, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError("z must be [N,C]")
    k = max(1, int(depth))
    out = np.empty_like(z)
    for t in range(len(z)):
        left = max(0, t - k + 1)
        out[t] = np.max(z[left:t + 1], axis=0)
    return out


def upper_cvar(x: np.ndarray, tail_fraction: float, axis: int = 0) -> np.ndarray:
    """Mean of the largest tail_fraction values along axis."""
    x = np.asarray(x, dtype=np.float32)
    if not (0.0 < float(tail_fraction) <= 1.0):
        raise ValueError("tail_fraction must be in (0,1]")
    n = x.shape[axis]
    k = max(1, int(np.ceil(n * float(tail_fraction))))
    part = np.partition(x, kth=n - k, axis=axis)
    sl = [slice(None)] * x.ndim
    sl[axis] = slice(n - k, n)
    return np.mean(part[tuple(sl)], axis=axis).astype(np.float32)


def persistent_channel_risk(
    z_sequence: np.ndarray,
    sweep_depth: int,
    tail_fraction: float,
) -> Dict[str, np.ndarray]:
    """Build a parameter-light persistent channel prior.

    1) Causal rolling max preserves the empirically useful max-over-origin signal.
    2) Upper-tail mean asks whether the channel repeatedly exhibits large excess.
    3) A robust across-channel z-score converts persistence into a soft risk in [0,1]
       without assuming an attacked-channel fraction.
    """
    z = np.asarray(z_sequence, dtype=np.float32)
    roll = rolling_max(z, sweep_depth)
    score = upper_cvar(roll, tail_fraction, axis=0)
    med = float(np.median(score))
    scale = max(float(1.4826 * np.median(np.abs(score - med))), 1e-6)
    robust_z = (score - med) / scale
    pos = np.maximum(robust_z, 0.0)
    risk = pos / (1.0 + pos)
    return {
        "rolling_max": roll.astype(np.float32),
        "persistence_score": score.astype(np.float32),
        "persistence_robust_z": robust_z.astype(np.float32),
        "persistent_risk": risk.astype(np.float32),
    }


def local_thresholds(z_sequence: np.ndarray, repair_fpr: float) -> np.ndarray:
    """Per-channel empirical upper threshold controlling the local repair tail."""
    z = np.asarray(z_sequence, dtype=np.float32)
    if z.ndim != 2:
        raise ValueError("z_sequence must be [N,C]")
    if not (0.0 < float(repair_fpr) < 0.5):
        raise ValueError("repair_fpr must be in (0,0.5)")
    return np.quantile(z, 1.0 - float(repair_fpr), axis=0).astype(np.float32)


def local_activation(z: np.ndarray, threshold: np.ndarray) -> Dict[str, np.ndarray]:
    """Bounded local activation derived only from excess beyond the empirical tail."""
    z = np.asarray(z, dtype=np.float32)
    thr = np.asarray(threshold, dtype=np.float32).reshape(1, -1)
    excess = np.maximum(z - thr, 0.0)
    activation = excess / (1.0 + excess)
    return {"local_excess": excess.astype(np.float32), "local_activation": activation.astype(np.float32)}


def build_repair_weights(
    z_sequence: np.ndarray,
    persistent_risk: np.ndarray,
    threshold: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Combine persistent channel evidence with current transition activation.

    There is deliberately no separate origin-contrast module: persistence answers
    *which channel*, while the local upper-tail excess answers *when*.
    """
    local = local_activation(z_sequence, threshold)
    risk = np.asarray(persistent_risk, dtype=np.float32).reshape(1, -1)
    weight = risk * local["local_activation"]
    return {**local, "repair_weight": weight.astype(np.float32)}


def normalized_keep_per_channel(
    student: torch.Tensor,
    teacher: torch.Tensor,
    data_scale: torch.Tensor,
) -> torch.Tensor:
    """Dimensionless teacher-preservation error, [B,C]."""
    if student.shape != teacher.shape or student.ndim != 3:
        raise ValueError("student/teacher must have equal [B,H,C] shape")
    return torch.mean(torch.abs(student - teacher), dim=1) / (data_scale[None, :] + EPS)


def student_revision_z(
    student_current: torch.Tensor,
    teacher_previous: torch.Tensor,
    revision_scale: torch.Tensor,
    expected_median: torch.Tensor,
    expected_scale: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Student revision and z relative to a frozen previous-origin teacher anchor.

    All envelope statistics are fixed teacher-side quantities. This prevents the student
    from jointly moving both origins to manufacture a small revision.
    """
    rev = student_current[:, :-1, :] - teacher_previous[:, 1:, :]
    r_std = rev / (revision_scale[None, :, :] + EPS)
    r_ch = torch.sqrt(torch.mean(r_std.square(), dim=1) + EPS)
    z = (r_ch - expected_median) / (expected_scale + EPS)
    return r_ch, z


def pare_losses(
    student_current: torch.Tensor,
    teacher_current: torch.Tensor,
    teacher_previous: torch.Tensor,
    revision_scale: torch.Tensor,
    expected_median: torch.Tensor,
    expected_scale: torch.Tensor,
    local_threshold: torch.Tensor,
    repair_weight: torch.Tensor,
    data_scale: torch.Tensor,
    lambda_keep: float,
) -> Dict[str, torch.Tensor]:
    """Two-term PARE objective: erase excess + preserve everything else."""
    _, z_student = student_revision_z(
        student_current,
        teacher_previous,
        revision_scale,
        expected_median,
        expected_scale,
    )
    violation = F.relu(z_student - local_threshold[None, :])
    w = repair_weight.clamp(0.0, 1.0)

    erase_denom = w.sum().clamp_min(1.0)
    loss_erase = (w * violation.square()).sum() / erase_denom

    keep_pc = normalized_keep_per_channel(student_current, teacher_current, data_scale)
    keep_w = 1.0 - w
    keep_denom = keep_w.sum().clamp_min(1.0)
    loss_keep = (keep_w * keep_pc).sum() / keep_denom

    total = loss_erase + float(lambda_keep) * loss_keep
    return {
        "loss": total,
        "erase_loss": loss_erase,
        "keep_loss": loss_keep,
        "student_z": z_student,
        "violation": violation,
    }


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


def save_core_summary(path: str | Path, cfg: PAREConfig, arrays: Dict[str, np.ndarray]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    out = {
        "config": asdict(cfg),
        "persistence_score": distribution_summary(arrays["persistence_score"]),
        "persistent_risk": distribution_summary(arrays["persistent_risk"]),
        "local_threshold": distribution_summary(arrays["local_threshold"]),
        "repair_weight": distribution_summary(arrays["repair_weight"]),
    }
    with open(p, "w") as f:
        json.dump(out, f, indent=2)
