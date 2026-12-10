import numpy as np
import torch

from fire_v3_core import (
    TorchChannelEnvelope,
    calibrate_safe_thresholds,
    causal_origin_contrast,
    effective_thresholds,
)


def main():
    centers = np.tile(np.arange(5, dtype=np.float32), (3, 1))
    medians = 0.5 + 0.3 * centers
    scales = np.full_like(centers, 0.2)
    counts = np.array([5, 5, 5], dtype=np.int64)
    env = TorchChannelEnvelope(centers, medians, scales, counts)
    q = torch.tensor([[0.5, 1.5, 3.5], [2.2, 0.1, 4.5]], requires_grad=True)
    m, s = env(q)
    (m + s).sum().backward()
    assert torch.isfinite(q.grad).all()

    rng = np.random.default_rng(1)
    zseq = rng.normal(size=(500, 3)).astype(np.float32)
    cal = calibrate_safe_thresholds(zseq, 6, 0.99, 0.99)
    raw = rng.normal(size=(8, 6, 3)).astype(np.float32)
    a = causal_origin_contrast(raw)
    eff = effective_thresholds(raw, cal["abs_threshold"], cal["jump_threshold"])
    assert a.shape == raw.shape
    assert eff.shape == raw.shape
    assert np.isfinite(eff).all()
    print("FIRE-v3 core synthetic checks passed")


if __name__ == "__main__":
    main()
