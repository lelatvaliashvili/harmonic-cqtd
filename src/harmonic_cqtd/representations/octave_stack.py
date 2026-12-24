"""Power-of-two octave alignment baseline."""

from typing import Tuple

import torch

from .harmonic_stack import rounded_harmonic_gather


def octave_gather(
    cqt: torch.Tensor, bins_per_octave: int, n_levels: int = 4
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gather ratios ``1,2,4,8,...`` for every candidate frequency bin."""
    ratios = tuple(float(2**level) for level in range(n_levels))
    return rounded_harmonic_gather(cqt, bins_per_octave, ratios)

