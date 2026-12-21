import torch

from harmonic_codec.representations.octave_stack import octave_gather


def test_octave_stack_has_power_of_two_channels():
    cqt = torch.zeros(1, 100, 4, 2)
    aligned, mask = octave_gather(cqt, bins_per_octave=12, n_levels=4)
    assert aligned.shape == (1, 4, 2, 4, 100)
    assert mask.shape == (4, 100)

