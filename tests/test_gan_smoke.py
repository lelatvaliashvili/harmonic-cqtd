"""One tiny D/G update verifies detach and gradient flow, not audio quality."""

import pytest
import torch
from torch import nn

from harmonic_codec.discriminators import (
    MultiScaleHarmonicCQTD,
    MSSBCQTDConfig,
    MultiScaleSubbandCQTDiscriminator,
)
from harmonic_codec.losses import discriminator_lsgan_loss, generator_lsgan_loss


@pytest.mark.parametrize("mode", [None, "octave", "rounded", "fractional"])
def test_tiny_adversarial_update_is_finite(mode):
    torch.manual_seed(1)
    generator = nn.Conv1d(1, 1, kernel_size=3, padding=1)
    config = MSSBCQTDConfig(
        sampling_rate=8_000,
        filters=4,
        max_filters=8,
        dilations=(1,),
        hop_lengths=(128,),
        n_octaves=(5,),
        bins_per_octave=(12,),
    )
    discriminator = (
        MultiScaleSubbandCQTDiscriminator(config)
        if mode is None
        else MultiScaleHarmonicCQTD(config, representation_config=mode)
    )
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    real = torch.randn(1, 1, 4_096)

    discriminator_optimizer.zero_grad()
    generated = generator(real)
    real_scores, _ = discriminator(real)
    detached_fake_scores, _ = discriminator(generated.detach())
    discriminator_loss = discriminator_lsgan_loss(real_scores, detached_fake_scores)
    discriminator_loss.backward()
    discriminator_optimizer.step()
    assert all(parameter.grad is None for parameter in generator.parameters())

    generator_optimizer.zero_grad()
    generated = generator(real)
    fake_scores, _ = discriminator(generated)
    generator_loss = generator_lsgan_loss(fake_scores)
    generator_loss.backward()
    generator_optimizer.step()

    assert torch.isfinite(discriminator_loss)
    assert torch.isfinite(generator_loss)
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in generator.parameters()
    )
