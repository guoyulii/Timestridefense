import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "methods" / "ogsi" / "common"))

from ogsi_core import (
    bounded_origin_invariance_loss,
    calibrate_revision_envelope,
    ogsi_mix_loss,
    origin_lattice_numpy,
    score_ratio_to_reliability,
    weighted_median_1d,
)
from ogsi_dataset import AdjacentOriginPairDataset
from timeguard_metrics import timeguard_fder


def test_origin_lattice_alignment():
    B, O, H, C = 1, 4, 7, 1
    K = O - 1
    f = np.zeros((B, O, H, C), dtype=np.float32)
    for j in range(O):
        origin_shift = j - K
        for h in range(H):
            f[0, j, h, 0] = origin_shift + h
    lattice, mask = origin_lattice_numpy(f)
    for j in range(O):
        for q in range(H):
            if mask[j, q] > 0:
                assert abs(float(lattice[0, j, q, 0]) - q) < 1e-6


def test_reliability_is_continuous_and_monotone():
    rho = np.array([0.0, 0.25, 0.5, 0.9, 1.0, 2.0], dtype=np.float32)
    w = score_ratio_to_reliability(rho)
    assert np.all(np.diff(w) <= 1e-8)
    assert abs(float(w[0]) - 1.0) < 1e-8
    assert abs(float(w[2]) - 0.25) < 1e-8
    assert float(w[-1]) == 0.0


def test_weighted_median_rejects_low_weight_outlier():
    x = np.array([0.0, 0.1, -0.1, 100.0])
    w = np.array([1.0, 1.0, 1.0, 0.01])
    med = weighted_median_1d(x, w)
    assert abs(med) <= 0.1


def test_revision_envelope_uses_aligned_adjacent_origins():
    N, H, C = 200, 6, 1
    # Same absolute future follows value = absolute time. Perfectly aligned adjacent
    # origins therefore have zero revision.
    p = np.zeros((N, H, C), dtype=np.float32)
    for i in range(N):
        p[i, :, 0] = np.arange(i, i + H, dtype=np.float32)
    w = np.ones((N, C), dtype=np.float32)
    center, scale, radius, _ = calibrate_revision_envelope(p, w, 0.01)
    assert np.max(np.abs(center)) < 1e-6
    assert np.all(radius > 0)
    assert np.max(radius) < 1e-2


def test_bounded_invariance_zero_inside_and_positive_outside():
    B, H, C = 1, 5, 1
    prev = torch.tensor([[[0.0], [1.0], [2.0], [3.0], [4.0]]])
    # Aligned current horizons 0..3 match previous horizons 1..4.
    cur_good = torch.tensor([[[1.0], [2.0], [3.0], [4.0], [9.0]]], requires_grad=True)
    center = torch.zeros(H - 1, C)
    radius = torch.full((H - 1, C), 0.5)
    loss_good, excess_good = bounded_origin_invariance_loss(cur_good, prev, center, radius)
    assert float(loss_good.detach().max()) == 0.0
    assert float(excess_good.detach().max()) == 0.0

    cur_bad = torch.tensor([[[3.0], [4.0], [5.0], [6.0], [9.0]]], requires_grad=True)
    loss_bad, excess_bad = bounded_origin_invariance_loss(cur_bad, prev, center, radius)
    assert float(loss_bad.detach().item()) > 0.0
    assert float(excess_bad.detach().mean()) > 0.0


def test_previous_origin_is_stop_gradient_anchor():
    B, H, C = 1, 4, 1
    cur = torch.tensor([[[3.0], [4.0], [5.0], [6.0]]], requires_grad=True)
    prev = torch.tensor([[[0.0], [1.0], [2.0], [3.0]]], requires_grad=True)
    center = torch.zeros(H - 1, C)
    radius = torch.zeros(H - 1, C)
    loss, _ = bounded_origin_invariance_loss(cur, prev, center, radius)
    loss.mean().backward()
    assert cur.grad is not None and float(cur.grad.abs().sum()) > 0
    assert prev.grad is None


def test_ogsi_gate_refuses_untrusted_anchor():
    sup = torch.ones((2, 2))
    inv = torch.ones((2, 2))
    cur_w = torch.tensor([[0.0, 0.0], [0.5, 0.5]])
    prev_w = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    _, d = ogsi_mix_loss(sup, inv, cur_w, prev_w)
    gate = d["invariance_gate"]
    assert abs(float(gate[0, 0]) - 1.0) < 1e-8
    assert float(gate[0, 1]) == 0.0
    assert abs(float(gate[1, 0]) - 0.5) < 1e-8
    assert float(gate[1, 1]) == 0.0


class DummyBase:
    use_timestamps = False
    def __len__(self):
        return 3
    def __getitem__(self, i):
        return (torch.tensor([i]), torch.tensor([i + 10]), torch.tensor([i + 10]), torch.tensor(i))


def test_pair_dataset_is_adjacent():
    ds = AdjacentOriginPairDataset(DummyBase())
    assert len(ds) == 2
    cur, prev = ds[0]
    assert int(cur[-1]) == 1
    assert int(prev[-1]) == 0
    cur, prev = ds[1]
    assert int(cur[-1]) == 2
    assert int(prev[-1]) == 1


def test_timeguard_fder_reference():
    out = timeguard_fder(
        16.65489387512207,
        10.97182559967041,
        17.0361385345459,
        16.32022476196289,
    )
    assert abs(out["FDER"] - 0.6526687197063445) < 1e-10
