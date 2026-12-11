import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "fogu" / "common"))

from fogu_core import (
    FOGUExposureCalibrator,
    FOGUExposureConfig,
    best_suffix_exposure_numpy,
    build_chronological_forecast_stacks,
    make_training_exposure,
    origin_lattice_numpy,
    projected_erase_direction,
    projected_recovery_direction,
)
from timeguard_metrics import timeguard_fder


def test_origin_alignment():
    B, O, H, C = 1, 4, 7, 1
    f = np.zeros((B, O, H, C), np.float32)
    K = O - 1
    for j in range(O):
        start = j - K
        for h in range(H):
            f[0, j, h, 0] = start + h
    x, m = origin_lattice_numpy(f)
    for j in range(O):
        for q in range(H):
            if m[j, q]:
                assert abs(float(x[0, j, q, 0]) - q) < 1e-6


def _synthetic_stacks(n=256, O=7, H=12, C=4, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 0.2, size=(n, H, C)).astype(np.float32)
    f = np.zeros((n, O, H, C), np.float32)
    K = O - 1
    for j in range(O):
        off = K - j
        nn = H - off
        f[:, j, off:off+nn, :] = latent[:, :nn, :] + rng.normal(
            0, 0.02, size=(n, nn, C)
        ).astype(np.float32)
    return f


def test_exposure_detects_structured_takeover_and_horizon_attribution():
    f = _synthetic_stacks()
    cal = FOGUExposureCalibrator(
        FOGUExposureConfig(origin_depth=6, isolation_fpr=.01, scale_floor_ratio=.05)
    )
    cal.fit(f[:128])

    attacked = f[128:].copy()
    O = attacked.shape[1]
    H = attacked.shape[2]
    pat = np.array([2, -2, 2, -2, 1, -1, 0, 0, 0, 0, 0, 0], np.float32)
    # Progressive suffix takeover on channel 0.
    for j in range(O-3, O):
        amp = (j - (O-3) + 1) / 3.0
        off = (O-1) - j
        n = H - off
        attacked[:, j, off:off+n, 0] += amp * pat[:n]

    score, dstd, _ = best_suffix_exposure_numpy(attacked, cal.scale)
    exp = make_training_exposure(score, dstd, cal.threshold_channel)
    assert np.mean(exp["suspicious"][:, 0]) > 0.7
    # Channel 0 should be substantially more suspicious than untouched channels.
    assert np.mean(exp["score_ratio"][:, 0]) > 2.0 * np.mean(exp["score_ratio"][:, 1:])
    # Horizon attribution should concentrate on the injected prefix rather than last steps.
    w = np.mean(exp["suspicious_horizon_weight"][:, :, 0], axis=0)
    assert np.sum(w[:6]) > np.sum(w[6:])


def test_reliable_weights_vanish_on_suspicious_coordinates():
    score = np.array([[0.5, 2.0]], np.float32)
    thr = np.array([1.0, 1.0], np.float32)
    d = np.ones((1, 3, 2), np.float32)
    out = make_training_exposure(score, d, thr)
    assert out["suspicious"][0, 0] == 0
    assert out["suspicious"][0, 1] == 1
    assert out["reliable_weight"][0, 1] == 0
    assert out["reliable_weight"][0, 0] > 0


def test_projected_erase_satisfies_reliable_constraint():
    p = torch.zeros(2, requires_grad=True)
    # Deliberately conflicting gradients.
    gp = [torch.tensor([1.0, 1.0])]
    gr = [torch.tensor([1.0, 0.0])]
    d, _ = projected_erase_direction(gp, gr, [p])
    assert torch.dot(gr[0], d[0]).item() <= 1e-6
    # Still retains the orthogonal suspicious component.
    assert d[0][1].item() > 0.9


def test_projected_recovery_does_not_reduce_suspicious_loss_first_order():
    p = torch.zeros(2, requires_grad=True)
    gp = [torch.tensor([1.0, 0.0])]
    gr = [torch.tensor([1.0, 1.0])]
    d, _ = projected_recovery_direction(gp, gr, [p])
    assert torch.dot(gp[0], d[0]).item() >= -1e-6
    # Keeps a useful reliable descent component in the orthogonal direction.
    assert d[0][1].item() < -0.9


def test_timeguard_fder_matches_existing_fotr_v2_reference():
    out = timeguard_fder(
        16.65489387512207,
        10.97182559967041,
        17.0361385345459,
        16.32022476196289,
    )
    assert abs(out["FDER"] - 0.6526687197063445) < 1e-10
