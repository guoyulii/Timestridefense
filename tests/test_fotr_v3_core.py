import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "fotr_v3" / "common"))
sys.path.insert(0, str(ROOT))

from fotr_v3_core import (
    FOTRv3Calibrator,
    FOTRv3Config,
    origin_lattice_numpy,
    solve_pattern_locked_takeover_torch,
    suffix_basis,
)
from timeguard_metrics import timeguard_fder


def _make_forecasts(B, O, H, C, pattern=None, attacked_channels=(), attack_samples=(), amplitude=0.0, onset=3, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(0, 0.15, size=(B, H, C)).astype(np.float32)
    f = np.zeros((B, O, H, C), np.float32)
    K = O - 1
    exposure = suffix_basis(O, onset) if pattern is not None else np.zeros(O, np.float32)
    aset = set(int(x) for x in attack_samples)
    cset = set(int(x) for x in attacked_channels)
    for j in range(O):
        off = K - j
        n = H - off
        for b in range(B):
            f[b, j, off:off+n] = latent[b, :n]
            # small ordinary cross-origin noise
            f[b, j, off:off+n] += rng.normal(0, 0.03, size=(n, C)).astype(np.float32)
            if pattern is not None and b in aset:
                for c in cset:
                    f[b, j, off:off+n, c] += float(amplitude) * exposure[j] * pattern[:n]
    return f, latent


def test_origin_alignment():
    B, O, H, C = 1, 5, 8, 1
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


def test_calibrator_recovers_recurrent_pattern():
    B, O, H, C = 160, 6, 10, 8
    p = np.array([0.0, 0.4, 1.0, 0.7, -0.2, -0.8, -0.5, 0.25, 0.0, 0.0], np.float32)
    p /= np.linalg.norm(p)
    attack_samples = [i for i in range(B) if i % 4 == 0]  # includes discovery half repeatedly
    f, _ = _make_forecasts(
        B, O, H, C,
        pattern=p,
        attacked_channels=(0, 1, 2, 3),
        attack_samples=attack_samples,
        amplitude=1.8,
        onset=2,
        seed=2,
    )
    cal = FOTRv3Calibrator(FOTRv3Config(origin_depth=O-1, calibration_fpr=0.05, scale_floor_ratio=0.05))
    cal.fit(f)
    q = H - (O - 1)
    cos = abs(float(np.dot(cal.pattern_raw[:q], p[:q]) / (np.linalg.norm(cal.pattern_raw[:q]) * np.linalg.norm(p[:q]))))
    assert cos > 0.85


def test_pattern_locked_removes_structured_takeover():
    B, O, H, C = 4, 6, 10, 3
    p = np.array([0.0, 0.5, 1.0, 0.6, -0.2, -0.7, -0.4, 0.2, 0.0, 0.0], np.float32)
    p /= np.linalg.norm(p)
    f, latent = _make_forecasts(
        B, O, H, C,
        pattern=p,
        attacked_channels=(0,),
        attack_samples=range(B),
        amplitude=2.0,
        onset=2,
        seed=3,
    )
    raw = f[:, -1, :, 0]
    raw_err = np.mean(np.abs(raw - latent[:, :, 0]))
    out = solve_pattern_locked_takeover_torch(
        torch.tensor(f),
        scale=torch.ones(H, C),
        pattern_raw=torch.tensor(p),
        threshold_channel=torch.full((C,), 0.05),
    )
    defended = out["defended_forecast"].numpy()[:, :, 0]
    def_err = np.mean(np.abs(defended - latent[:, :, 0]))
    assert def_err < raw_err * 0.35
    assert float(out["active_channels"][:, 0].float().mean()) == 1.0


def test_pattern_lock_rejects_orthogonal_clean_revision():
    B, O, H, C = 3, 6, 10, 2
    p = np.array([0.0, 0.5, 1.0, 0.6, -0.2, -0.7, -0.4, 0.2, 0.0, 0.0], np.float32)
    p /= np.linalg.norm(p)
    # Construct a pattern orthogonal to p.
    q = np.roll(p, 2).astype(np.float32)
    q = q - np.dot(q, p) * p
    q /= np.linalg.norm(q)
    f, latent = _make_forecasts(B, O, H, C, pattern=None, seed=4)
    expo = suffix_basis(O, 2)
    K = O - 1
    for j in range(O):
        off = K - j
        n = H - off
        f[:, j, off:off+n, 0] += 2.5 * expo[j] * q[:n]
    out = solve_pattern_locked_takeover_torch(
        torch.tensor(f),
        scale=torch.ones(H, C),
        pattern_raw=torch.tensor(p),
        threshold_channel=torch.full((C,), 0.20),
    )
    # The strong but orthogonal clean update should not be aggressively removed.
    assert float(out["active_channels"][:, 0].float().mean()) < 0.5


def test_timeguard_fder_reference():
    out = timeguard_fder(
        16.65489387512207,
        10.97182559967041,
        17.0361385345459,
        16.32022476196289,
    )
    assert abs(out["FDER"] - 0.6526687197063445) < 1e-10
