import torch

from harmonic_codec.representations.harmonic_stack import (
    fractional_harmonic_gather,
    harmonic_offsets,
)


def test_known_offsets_at_24_bins_per_octave():
    offsets = harmonic_offsets([1, 2, 3, 4], 24)
    expected_exact = torch.tensor([0.0, 24.0, 48.0], dtype=torch.float64)
    torch.testing.assert_close(offsets[[0, 1, 3]], expected_exact)
    expected_third = 24.0 * torch.log2(torch.tensor(3.0, dtype=torch.float64))
    torch.testing.assert_close(offsets[2], expected_third)


def test_fractional_gather_shape_mask_and_gradient():
    cqt = torch.randn(2, 120, 10, 2, requires_grad=True)
    aligned, mask = fractional_harmonic_gather(cqt, 24, [1, 2, 3, 4])

    assert aligned.shape == (2, 4, 2, 10, 120)
    assert mask.shape == (4, 120)

    aligned.square().mean().backward()
    assert cqt.grad is not None

