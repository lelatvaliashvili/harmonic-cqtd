"""Align complex single-CQT coefficients before octave splitting."""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping

import torch

from .harmonic_stack import DEFAULT_RATIOS, fractional_harmonic_gather, rounded_harmonic_gather


@dataclass(frozen=True)
class Alignment:
    mode: str
    ratios: tuple[float, ...]

    def __call__(
        self, cqt: torch.Tensor, bins_per_octave: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [B,H,2,T,F] and [H,F]. Out-of-grid samples are zero."""
        if bins_per_octave <= 0:
            raise ValueError("bins_per_octave must be positive")
        gather = fractional_harmonic_gather if self.mode == "fractional" else rounded_harmonic_gather
        return gather(cqt, bins_per_octave, self.ratios)


def build_alignment(representation_config: Mapping[str, Any] | str) -> Alignment:
    """Accept a mode name or a single_cqt_gather representation YAML mapping."""
    cfg = {"alignment": representation_config} if isinstance(representation_config, str) else representation_config
    if cfg.get("type", "single_cqt_gather") != "single_cqt_gather":
        raise ValueError("Expected a single_cqt_gather representation")
    mode = cfg.get("alignment")
    # Aliases used by the original experiment YAML files.
    mode = {"integer_bin": "octave", "linear_interpolation": "fractional"}.get(mode, mode)
    if mode not in ("octave", "rounded", "fractional"):
        raise ValueError("Choose octave, rounded or fractional alignment")
    defaults = (1, 2, 4, 8) if mode == "octave" else DEFAULT_RATIOS
    ratios = tuple(float(r) for r in cfg.get("ratios", defaults))
    if not ratios or any(not isfinite(r) or r <= 0 for r in ratios):
        raise ValueError("Expected finite positive ratios")
    if mode == "octave" and any(not r.is_integer() or int(r).bit_count() != 1 for r in ratios):
        raise ValueError("Octave ratios must be integer powers of two")
    return Alignment(mode, ratios)
