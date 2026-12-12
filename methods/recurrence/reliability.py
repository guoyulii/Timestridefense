"""History reliability from a pooled, nonnegative linear forecasting proxy."""

import torch


def lag_weights(x, mask, history, horizon):
    """Fit each lead on unmarked histories and unmarked labels only."""
    from scipy.optimize import nnls

    windows = x.unfold(0, history + horizon, 1)
    flags = mask.unfold(0, history + horizon, 1)
    usable = ~flags[:, :, :history].any(-1)
    # Accumulate sufficient statistics in chunks, including an intercept.
    stats = x.new_zeros((horizon, history + 2, history + 2), dtype=torch.float64)
    for block, good, marks in zip(
        windows.split(512), usable.split(512), flags.split(512)
    ):
        values = block[good].double()
        valid = ~marks[good][:, history:]
        if not len(values):
            continue
        inputs = torch.cat((torch.ones_like(values[:, :1]), values[:, :history]), 1)
        for h in range(horizon):
            z = torch.cat((inputs, values[:, history + h : history + h + 1]), 1)[
                valid[:, h]
            ]
            stats[h] += z.T @ z
    result = x.new_full((history, horizon), 1 / history)
    for h, s in enumerate(stats.cpu().numpy()):
        if s[0, 0] <= history + 1:
            continue
        cov = s[1:, 1:] - s[1:, :1] @ s[:1, 1:] / s[0, 0]
        # Factor the centered Gram matrix to solve the original NNLS objective.
        import numpy as np

        eigen, vectors = np.linalg.eigh(cov)
        design = np.sqrt(eigen.clip(min=0))[:, None] * vectors.T
        coef = nnls(design[:, :-1], design[:, -1])[0]
        if coef.sum() > 0:
            result[:, h] = x.new_tensor(coef / coef.sum())
    return result


def reliability(mask, weights):
    history, horizon = weights.shape
    flags = mask.unfold(0, history + horizon, 1)
    good = ~flags[:, :, :history]
    out = (good.to(weights.dtype) @ weights).clamp_(0, 1)
    out.masked_fill_(good.all(-1, keepdim=True), 1)
    return out.masked_fill_(flags[:, :, history:], 0)
