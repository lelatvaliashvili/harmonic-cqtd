"""Shared GAN losses for baseline and harmonic discriminator experiments."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def discriminator_lsgan_loss(
    real_scores: Sequence[torch.Tensor], fake_scores: Sequence[torch.Tensor]
) -> torch.Tensor:
    """BigVGAN least-squares loss, summed over scales."""
    _require_matching_lengths(real_scores, fake_scores, "score")
    return sum(
        (1.0 - real).square().mean() + fake.square().mean()
        for real, fake in zip(real_scores, fake_scores)
    )


def generator_lsgan_loss(fake_scores: Sequence[torch.Tensor]) -> torch.Tensor:
    """Least-squares generator objective with target one."""
    if not fake_scores:
        raise ValueError("At least one fake score tensor is required.")
    return sum((1.0 - score).square().mean() for score in fake_scores)


def feature_matching_loss(
    real_features: Sequence[Sequence[torch.Tensor]],
    fake_features: Sequence[Sequence[torch.Tensor]],
) -> torch.Tensor:
    """Twice the sum of mean layerwise L1 distances, matching BigVGAN."""
    _require_matching_lengths(real_features, fake_features, "scale")
    losses = []
    for real_scale, fake_scale in zip(real_features, fake_features):
        _require_matching_lengths(real_scale, fake_scale, "feature map")
        losses.extend(
            F.l1_loss(fake, real)
            for real, fake in zip(real_scale, fake_scale)
        )
    if not losses:
        raise ValueError("At least one feature-map pair is required.")
    return 2 * sum(losses)


def _require_matching_lengths(first: Sequence, second: Sequence, name: str) -> None:
    if not first or not second:
        raise ValueError(f"At least one {name} is required.")
    if len(first) != len(second):
        raise ValueError(f"The numbers of {name}s must match.")


__all__ = ["discriminator_lsgan_loss", "generator_lsgan_loss", "feature_matching_loss"]
