import numpy as np
import torch
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "methods" / "pare" / "common"))
from pare_core import (
    persistent_channel_risk,
    local_thresholds,
    build_repair_weights,
    pare_losses,
)


def test_persistent_risk_finds_repeated_tail_channel():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 1, size=(1000, 8)).astype(np.float32)
    z[::10, 3] += 7.0
    out = persistent_channel_risk(z, sweep_depth=6, tail_fraction=0.05)
    assert int(np.argmax(out["persistent_risk"])) == 3


def test_repair_weight_requires_local_excess():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(500, 4)).astype(np.float32)
    thr = local_thresholds(z, repair_fpr=0.05)
    risk = np.array([0.0, 0.5, 0.8, 1.0], np.float32)
    d = build_repair_weights(z, risk, thr)
    assert np.all(d["repair_weight"][z <= thr[None, :]] == 0)


def test_pare_loss_is_zero_erase_when_student_safe():
    B,H,C = 2,4,3
    prev = torch.zeros(B,H,C)
    cur = torch.zeros(B,H,C, requires_grad=True)
    med = torch.ones(B,C) * 1.0
    scale = torch.ones(B,C)
    rscale = torch.ones(H-1,C)
    thr = torch.ones(C) * 2.0
    w = torch.ones(B,C)
    dscale = torch.ones(C)
    out = pare_losses(cur, cur.detach(), prev, rscale, med, scale, thr, w, dscale, 1.0)
    assert float(out["erase_loss"].detach()) == 0.0
