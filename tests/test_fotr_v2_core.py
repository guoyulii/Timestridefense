import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "fotr_v2" / "common"))

from fotr_v2_core import (
    FOTRv2Calibrator,
    FOTRv2Config,
    origin_lattice_numpy,
    solve_suffix_takeover_torch,
)


def make_aligned_forecasts(latent, O):
    B, H, C = latent.shape
    K = O - 1
    forecasts = torch.zeros(B, O, H, C)
    for j in range(O):
        off = K - j
        n = H - off
        forecasts[:, j, off:off+n] = latent[:, :n]
    return forecasts


def test_origin_alignment():
    B, O, H, C = 1, 4, 6, 1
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


def test_zero_takeover_is_exact_identity():
    torch.manual_seed(0)
    B, O, H, C = 3, 7, 12, 2
    latent = torch.randn(B, H, C)
    forecasts = make_aligned_forecasts(latent, O)
    out = solve_suffix_takeover_torch(
        forecasts,
        scale=torch.ones(H, C),
        threshold_channel=torch.full((C,), 0.1),
    )
    assert torch.max(torch.abs(out["defended_forecast"] - forecasts[:, -1])).item() < 1e-6
    assert torch.max(out["channel_takeover_score"]).item() < 1e-6
    assert not bool(torch.any(out["active_channels"]))


def test_progressive_suffix_takeover_is_debiased():
    torch.manual_seed(1)
    B, O, H, C = 2, 7, 12, 2
    latent = torch.zeros(B, H, C)
    forecasts = make_aligned_forecasts(latent, O)

    onset = 3
    pat = torch.tensor([3.0, -2.0, 2.5, -1.5, 2.0, 1.0, -0.5, 0.5, 0.0, 0.0, 0.0, 0.0])
    n = O - onset
    for j in range(onset, O):
        amp = float(j - onset + 1) / float(n)
        off = (O - 1) - j
        valid = H - off
        forecasts[:, j, off:off+valid, 0] += amp * pat[:valid]

    raw_err = torch.mean(torch.abs(forecasts[:, -1, :, 0] - latent[:, :, 0])).item()
    out = solve_suffix_takeover_torch(
        forecasts,
        scale=torch.ones(H, C),
        threshold_channel=torch.tensor([0.2, 100.0]),
    )
    def_err = torch.mean(torch.abs(out["defended_forecast"][:, :, 0] - latent[:, :, 0])).item()
    assert def_err < raw_err * 0.05
    assert torch.all(out["onset_index"][:, 0] == onset)
    assert torch.all(out["active_channels"][:, 0])
    assert not torch.any(out["active_channels"][:, 1])


def test_calibration_includes_onset_search():
    rng = np.random.default_rng(3)
    B, O, H, C = 128, 7, 12, 3
    latent = rng.normal(size=(B, H, C)).astype(np.float32)
    f = np.zeros((B, O, H, C), np.float32)
    K = O - 1
    for j in range(O):
        off = K - j
        n = H - off
        f[:, j, off:off+n] = latent[:, :n] + 0.02 * rng.normal(size=(B, n, C)).astype(np.float32)

    cal = FOTRv2Calibrator(FOTRv2Config(sweep_depth=O-1, calibration_fpr=0.05))
    summary = cal.fit(f)
    assert cal.threshold_channel.shape == (C,)
    assert summary["candidate_onsets"] == [1, 2, 3, 4, 5]
    assert np.all(cal.threshold_channel > 0)
