"""Single-CQT integer-harmonic alignment operators."""

from __future__ import annotations

from typing import Sequence, Tuple

import torch


DEFAULT_RATIOS = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)


def harmonic_offsets(
    ratios: Sequence[float], bins_per_octave: int, rounded: bool = False
) -> torch.Tensor:
    ratios_tensor = torch.as_tensor(ratios, dtype=torch.float64)
    if torch.any(ratios_tensor <= 0):
        raise ValueError("Harmonic ratios must be positive.")
    offsets = bins_per_octave * torch.log2(ratios_tensor)
    return offsets.round() if rounded else offsets


def fractional_harmonic_gather(
    cqt: torch.Tensor,
    bins_per_octave: int,
    ratios: Sequence[float] = DEFAULT_RATIOS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return aligned ``[B,H,2,T,F]`` tensor and ``[H,F]`` validity mask."""
    if cqt.ndim != 4 or cqt.shape[-1] != 2:
        raise ValueError("Expected CQT shape [B,F,T,2].")
    _, n_bins, _, _ = cqt.shape
    offsets = harmonic_offsets(ratios, bins_per_octave).to(cqt.device, cqt.dtype)
    base = torch.arange(n_bins, device=cqt.device, dtype=cqt.dtype)
    channels, masks = [], []
    for offset in offsets:
        source = base + offset
        valid = (source >= 0) & (source <= n_bins - 1)
        lower_float = source.floor()
        upper_float = source.ceil()
        lower = lower_float.clamp(0, n_bins - 1).long()
        upper = upper_float.clamp(0, n_bins - 1).long()
        alpha = (source - lower_float).view(1, n_bins, 1, 1)
        sampled = (1 - alpha) * cqt[:, lower] + alpha * cqt[:, upper]
        channels.append(sampled * valid.view(1, n_bins, 1, 1))
        masks.append(valid)
    stacked = torch.stack(channels, dim=1)
    return stacked.permute(0, 1, 4, 3, 2).contiguous(), torch.stack(masks)


def rounded_harmonic_gather(
    cqt: torch.Tensor,
    bins_per_octave: int,
    ratios: Sequence[float] = DEFAULT_RATIOS,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Integer-bin approximation of harmonic alignment."""
    if cqt.ndim != 4 or cqt.shape[-1] != 2:
        raise ValueError("Expected CQT shape [B,F,T,2].")
    _, n_bins, _, _ = cqt.shape
    offsets = harmonic_offsets(ratios, bins_per_octave, rounded=True).long().to(cqt.device)
    base = torch.arange(n_bins, device=cqt.device)
    channels, masks = [], []
    for offset in offsets:
        source = base + offset
        valid = (source >= 0) & (source < n_bins)
        channels.append(cqt[:, source.clamp(0, n_bins - 1)] * valid.view(1, n_bins, 1, 1))
        masks.append(valid)
    stacked = torch.stack(channels, dim=1)
    return stacked.permute(0, 1, 4, 3, 2).contiguous(), torch.stack(masks)


def flatten_harmonic_channels(aligned: torch.Tensor) -> torch.Tensor:
    """Convert ``[B,H,2,T,F]`` to Conv2d-ready ``[B,2H,T,F]``."""
    batch, harmonics, components, frames, bins = aligned.shape
    if components != 2:
        raise ValueError("Expected real/imaginary component axis of size 2.")

    return aligned.reshape(batch,
                           harmonics * components,
                           frames,
                           bins)

