from __future__ import annotations
from typing import Dict
import numpy as np

EPS = 1e-12


def timeguard_fder(
    mae_c_undefended: float,
    mae_p_undefended: float,
    mae_c_defended: float,
    mae_p_defended: float,
) -> Dict[str, float]:
    c0 = float(mae_c_undefended)
    p0 = float(mae_p_undefended)
    c1 = max(float(mae_c_defended), EPS)
    p1 = max(float(mae_p_defended), EPS)
    rho_p = 1.0 - p0 / p1
    rho_c = 1.0 - c0 / c1
    fder = (max(0.0, rho_p) - max(0.0, rho_c) + 1.0) / 2.0
    return {
        "MAE_C_undefended": c0,
        "MAE_P_undefended": p0,
        "MAE_C": float(mae_c_defended),
        "MAE_P": float(mae_p_defended),
        "rho_MAE_C": float(rho_c),
        "rho_MAE_P": float(rho_p),
        "FDER": float(np.clip(fder, 0.0, 1.0)),
    }
