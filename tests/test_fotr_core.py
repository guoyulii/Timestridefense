import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "fotr" / "common"))

from fotr_core import origin_lattice_numpy, solve_takeover_torch


def test_origin_alignment():
    B, O, H, C = 1, 4, 6, 1
    f = np.zeros((B, O, H, C), np.float32)
    # Forecast value encodes absolute target time when origin starts at j.
    K = O - 1
    for j in range(O):
        start = j - K
        for h in range(H):
            f[0, j, h, 0] = start + h
    x, m = origin_lattice_numpy(f)
    # Every valid entry at current-relative q predicts absolute q.
    for j in range(O):
        for q in range(H):
            if m[j, q]:
                assert abs(float(x[0, j, q, 0]) - q) < 1e-6


def test_zero_takeover_is_identity():
    torch.manual_seed(0)
    B, O, H, C = 3, 5, 8, 2
    base = torch.randn(B, H, C)
    # All origins agree on the same absolute future where they overlap.
    forecasts = torch.zeros(B, O, H, C)
    K = O - 1
    for j in range(O):
        off = K - j
        n = H - off
        forecasts[:, j, off:off+n] = base[:, :n]
    out = solve_takeover_torch(
        forecasts,
        scale=torch.ones(H, C),
        lambda_channel=torch.full((C,), 10.0),
        solver_iters=30,
        solver_tol=1e-6,
    )
    assert torch.max(torch.abs(out["defended_forecast"] - forecasts[:, -1])).item() < 1e-4
    assert torch.max(out["channel_takeover_score"]).item() < 1e-4


def test_structured_takeover_is_removed():
    torch.manual_seed(1)
    B, O, H, C = 2, 6, 9, 2
    K = O - 1
    latent = torch.zeros(B, H, C)
    forecasts = torch.zeros(B, O, H, C)
    for j in range(O):
        off = K - j
        n = H - off
        forecasts[:, j, off:off+n] = latent[:, :n]
    # A coherent future pattern appears only in the latest two origins on channel 0.
    pat = torch.tensor([2.0, -1.5, 2.5, -2.0, 1.0, 0.5, -0.5, 0.0, 0.0])
    for j, amp in [(O-2, 0.7), (O-1, 1.0)]:
        off = K - j
        n = H - off
        forecasts[:, j, off:off+n, 0] += amp * pat[:n]
    raw_err = torch.mean(torch.abs(forecasts[:, -1, :, 0] - latent[:, :, 0])).item()
    out = solve_takeover_torch(
        forecasts,
        scale=torch.ones(H, C),
        lambda_channel=torch.tensor([0.25, 10.0]),
        solver_iters=80,
        solver_tol=1e-6,
    )
    def_err = torch.mean(torch.abs(out["defended_forecast"][:, :, 0] - latent[:, :, 0])).item()
    assert def_err < raw_err * 0.65
    assert torch.mean(out["channel_takeover_score"][:, 0]).item() > 0.2
    assert torch.mean(out["channel_takeover_score"][:, 1]).item() < 1e-4
