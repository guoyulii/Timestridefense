import torch
from methods.recurrence.reliability import lag_weights, reliability


def test_mask_and_lead_alignment():
    mask = torch.tensor([[True], [False], [False], [True], [False], [False]])
    w = torch.tensor([[0.9, 0.3], [0.1, 0.7]])
    actual = reliability(mask, w)
    torch.testing.assert_close(
        actual[:, 0], torch.tensor([[0.1, 0.0], [0.0, 1.0], [0.9, 0.3]])
    )


def test_no_marked_values_fit_or_supervision():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(700, 3, generator=gen)
    x[1::2] = x[::2]
    mask = torch.rand(x.shape, generator=gen) < 0.1
    w = lag_weights(x, mask, 4, 2)
    torch.testing.assert_close(w, lag_weights(x.masked_fill(mask, 1e5), mask, 4, 2))
    torch.testing.assert_close(w.sum(0), torch.ones(2))
    assert w[-1, 0] > 0.5
    assert (w >= 0).all()
    assert not reliability(mask, w)[mask.unfold(0, 6, 1)[:, :, 4:]].any()


def test_fallback():
    x = torch.ones(6, 2)
    mask = torch.ones_like(x, dtype=torch.bool)
    w = lag_weights(x, mask, 3, 2)
    torch.testing.assert_close(w, torch.full_like(w, 1 / 3))
    assert not reliability(mask, w).any()


def test_full_pipeline():
    from methods.recurrence.detector import detect

    x = torch.randn((600, 2), generator=torch.Generator().manual_seed(1)).cumsum(0)
    x[:, 0] = torch.tensor([1.0, 1.0, 1.0, -2.0, 3.0, -2.0]).repeat(100).cumsum(0)
    mask = torch.from_numpy(detect(x.numpy(), 6))
    w = reliability(mask, lag_weights(x, mask, 6, 3))
    assert mask.any() and not mask.all()
    assert w.shape == (592, 2, 3)
    assert torch.isfinite(w).all()
    assert not w[mask.unfold(0, 9, 1)[:, :, 6:]].any()
