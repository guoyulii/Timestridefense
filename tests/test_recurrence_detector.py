import numpy as np
from methods.recurrence.detector import detect, tokens, word_scores


def test_scan_matches_explicit_word_filter():
    x = np.cumsum(np.tile([1, 1, 1, -2, 3, -2], 100))[:, None]
    a = tokens(x)[:, 0]
    mask = detect(x, 6)
    expected = np.zeros_like(mask)
    for length in range(2, 7):
        scores = word_scores(a, length)
        for i, score in enumerate(scores):
            if np.ptp(a[i : i + length]) and score >= np.log2(len(x)) / 2:
                expected[i : i + length + 1] = True
    np.testing.assert_array_equal(mask, expected)
    assert mask.any()


def test_repeated_constant_increments_and_quiet_channels():
    x = np.column_stack([np.arange(500), np.zeros(500)])
    assert not detect(x).any()
