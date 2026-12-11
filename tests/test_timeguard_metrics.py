import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from timeguard_metrics import timeguard_fder


def test_current_fotr_v2_fder():
    out = timeguard_fder(
        16.65489387512207,
        10.97182559967041,
        17.0361385345459,
        16.32022476196289,
    )
    assert math.isclose(out["rho_MAE_C"], 0.02237858412871785, rel_tol=0, abs_tol=1e-10)
    assert math.isclose(out["rho_MAE_P"], 0.32771602354140683, rel_tol=0, abs_tol=1e-10)
    assert math.isclose(out["FDER"], 0.6526687197063445, rel_tol=0, abs_tol=1e-10)
