"""Standalone baseline validation for environments without pytest.

Run from the project root with::

    PYTHONPATH=src python scripts/validate_ms_sb_cqtd.py
"""

import math

import torch
from torch import nn

from harmonic_codec.discriminators import (
    MSSBCQTDConfig,
    MultiScaleSubbandCQTDiscriminator,
)
from harmonic_codec.losses import discriminator_lsgan_loss, generator_lsgan_loss


def main() -> None:
    torch.manual_seed(7)
    config = MSSBCQTDConfig(
        sampling_rate=8_000,
        filters=4,
        max_filters=16,
        filters_scale=2,
        dilations=(1, 2),
        hop_lengths=(128, 64),
        n_octaves=(5, 5),
        bins_per_octave=(12, 18),
    )
    discriminator = MultiScaleSubbandCQTDiscriminator(config)
    audio = torch.randn(2, 1, 4_096, requires_grad=True)
    cqt = discriminator.discriminators[0].compute_cqt(audio)
    assert cqt.shape[1:] == (60, 65, 2), cqt.shape

    scores, features = discriminator(audio)
    assert len(scores) == len(features) == 2
    assert all(len(scale) == 4 for scale in features)
    sum(score.mean() for score in scores).backward()
    assert audio.grad is not None and torch.isfinite(audio.grad).all()
    for scale in discriminator.discriminators:
        for octave_convolution in scale.conv_pres:
            assert all(
                parameter.grad is not None and torch.isfinite(parameter.grad).all()
                for parameter in octave_convolution.parameters()
            )

    time = torch.arange(4_096) / config.sampling_rate
    signals = {
        "silence": torch.zeros_like(time),
        "noise": torch.randn_like(time) * 0.1,
        "impulse": torch.nn.functional.one_hot(
            torch.tensor(2_048), num_classes=4_096
        ).float(),
        "sine": torch.sin(2 * math.pi * 220 * time),
        "harmonic": sum(
            torch.sin(2 * math.pi * harmonic * 110 * time) / harmonic
            for harmonic in range(1, 6)
        ),
        "near_nyquist": torch.sin(
            2 * math.pi * 0.9 * (config.sampling_rate / 2) * time
        ),
    }
    for name, signal in signals.items():
        signal_scores, signal_features = discriminator(signal.view(1, 1, -1))
        tensors = signal_scores + [item for scale in signal_features for item in scale]
        assert all(torch.isfinite(tensor).all() for tensor in tensors), name

    generator = nn.Conv1d(1, 1, kernel_size=3, padding=1)
    generator_optimizer = torch.optim.Adam(generator.parameters(), lr=1e-4)
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr=1e-4)
    real = torch.randn(1, 1, 4_096)

    discriminator_optimizer.zero_grad()
    generated = generator(real)
    real_scores, _ = discriminator(real)
    fake_scores, _ = discriminator(generated.detach())
    discriminator_loss = discriminator_lsgan_loss(real_scores, fake_scores)
    discriminator_loss.backward()
    discriminator_optimizer.step()
    assert all(parameter.grad is None for parameter in generator.parameters())

    generator_optimizer.zero_grad()
    generated = generator(real)
    fake_scores, _ = discriminator(generated)
    generator_loss = generator_lsgan_loss(fake_scores)
    generator_loss.backward()
    generator_optimizer.step()
    assert all(
        parameter.grad is not None and torch.isfinite(parameter.grad).all()
        for parameter in generator.parameters()
    )

    print("MS-SB-CQTD standalone validation passed")
    print("score shapes:", [tuple(score.shape) for score in scores])
    print("feature maps per scale:", [len(scale) for scale in features])
    print("controlled signals:", ", ".join(signals))
    print("D loss:", float(discriminator_loss.detach()))
    print("G loss:", float(generator_loss.detach()))


if __name__ == "__main__":
    main()
