from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

EPS = 1e-12


def timeguard_fder(
    mae_c_undefended: float,
    mae_p_undefended: float,
    mae_c_defended: float,
    mae_p_defended: float,
) -> Dict[str, float]:
    """TimeGuard Forecasting Defense Effectiveness Rating (FDER).

    rho_MAE_P = 1 - MAE_P^und / MAE_P
    rho_MAE_C = 1 - MAE_C^und / MAE_C
    FDER = [max(0, rho_MAE_P) - max(0, rho_MAE_C) + 1] / 2

    MAE_C: clean-input forecasting error (lower is better)
    MAE_P: triggered-input error to the attacker target pattern (higher is better)
    """
    c_und = float(mae_c_undefended)
    p_und = float(mae_p_undefended)
    c_def = max(float(mae_c_defended), EPS)
    p_def = max(float(mae_p_defended), EPS)

    rho_p = 1.0 - p_und / p_def
    rho_c = 1.0 - c_und / c_def
    fder = (max(0.0, rho_p) - max(0.0, rho_c) + 1.0) / 2.0
    fder = float(np.clip(fder, 0.0, 1.0))

    return {
        "MAE_C_undefended": c_und,
        "MAE_C": float(mae_c_defended),
        "MAE_P_undefended": p_und,
        "MAE_P": float(mae_p_defended),
        "rho_MAE_C": float(rho_c),
        "rho_MAE_P": float(rho_p),
        "FDER": fder,
    }


def inference_detection_metrics(
    attack_scores: np.ndarray,
    clean_scores: np.ndarray,
    attack_flags: np.ndarray,
    clean_flags: np.ndarray,
) -> Dict[str, float]:
    """TimeGuard-style inference-time AUROC/F1 plus useful diagnostics.

    `scores` are continuous detection scores used for AUROC.
    `flags` are the defense's own deployment-time binary decisions; no oracle
    threshold is fitted for F1.
    """
    attack_scores = np.asarray(attack_scores, dtype=np.float64).reshape(-1)
    clean_scores = np.asarray(clean_scores, dtype=np.float64).reshape(-1)
    attack_flags = np.asarray(attack_flags, dtype=bool).reshape(-1)
    clean_flags = np.asarray(clean_flags, dtype=bool).reshape(-1)

    y_true = np.concatenate([
        np.ones(len(attack_scores), dtype=np.int64),
        np.zeros(len(clean_scores), dtype=np.int64),
    ])
    scores = np.concatenate([attack_scores, clean_scores])
    y_pred = np.concatenate([attack_flags, clean_flags]).astype(np.int64)

    return {
        "AUROC": float(roc_auc_score(y_true, scores)),
        "AUPRC": float(average_precision_score(y_true, scores)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "attack_detection_rate": float(np.mean(attack_flags)),
        "clean_false_positive_rate": float(np.mean(clean_flags)),
    }


def fotr_v2_sample_detection_from_npz(
    attack_npz: str,
    clean_npz: str,
) -> Dict[str, float]:
    """Compute sample-level inference metrics from FOTR-v2 diagnostics."""
    a = np.load(attack_npz)
    c = np.load(clean_npz)

    attack_scores = np.max(a["channel_takeover_score"], axis=1)
    clean_scores = np.max(c["channel_takeover_score"], axis=1)

    # Deployment-consistent binary decision: a sample is flagged when at least
    # one channel is selected by FOTR-v2's calibrated suffix-takeover test.
    attack_flags = np.any(a["active_channels"].astype(bool), axis=1)
    clean_flags = np.any(c["active_channels"].astype(bool), axis=1)

    return inference_detection_metrics(
        attack_scores, clean_scores, attack_flags, clean_flags
    )
