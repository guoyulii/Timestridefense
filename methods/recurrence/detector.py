"""Channelwise trajectory recurrence on the observed training split."""

import numpy as np


def tokens(x):
    d = np.diff(np.asarray(x, dtype=np.float64), axis=0)
    scale = np.median(abs(d), axis=0)
    scale = np.where(scale > 0, scale, np.std(d, axis=0))
    return (
        np.clip(np.rint(2 * d / np.where(scale > 0, scale, 1)), -12, 12).astype(
            np.int32
        )
        + 12
    )


def word_scores(a, length, folds=5):
    """a contains one channel of increments. Return one score per word start."""
    n = len(a) - length + 1
    key = np.zeros(n, np.int64)
    for i in range(length):
        key = 25 * key + a[i : i + n]
    _, ids = np.unique(key, return_inverse=True)
    ids = ids.ravel()
    out = np.zeros(n)
    constant = (25**length - 1) // 2
    for block in np.array_split(np.arange(n), folds):
        keep = np.ones(n, bool)
        keep[max(0, block[0] - length) : block[-1] + length + 1] = False
        if not keep.any():
            raise ValueError("insufficient samples for purged folds")
        count = np.bincount(ids[keep], minlength=ids.max() + 1)[ids[block]]
        expected = np.full(len(block), float(keep.sum()))
        for j in range(length):
            p = np.bincount(a[j : j + n][keep], minlength=25) / keep.sum()
            expected *= p[a[block + j]]
        out[block] = np.log2((count + 1) / (expected + 1))
    out[key == constant] = 0  # ignore words made entirely of zero increments
    return np.maximum(out, 0)


def detect(x, history=12):
    """Return a boolean mask of the raw coordinates covered by recurring words."""
    if not 2 <= history <= 13:
        raise ValueError("base-25 int64 encoding supports 2..13 increments")
    if (
        x.ndim != 2
        or not x.shape[1]
        or not np.isfinite(x).all()
        or len(x) < 5 * history
    ):
        raise ValueError("expected finite time x channels training series")
    a = tokens(x)
    mask = np.zeros(x.shape, bool)
    nonconstant = np.zeros_like(a, dtype=bool)
    threshold = np.log2(len(x)) / 2
    for m in range(2, history + 1):
        score = np.column_stack([word_scores(v, m) for v in a.T])
        n = len(score)
        nonconstant[:n] |= a[:n] != a[m - 1 :]
        hits = nonconstant[:n] & (score.astype(np.float32) >= threshold)
        # A word of m increments touches m+1 raw observations.
        for offset in range(m + 1):
            mask[offset : offset + n] |= hits
    return mask
