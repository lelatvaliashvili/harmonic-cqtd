import pytest
import torch

from harmonic_codec.representations.canonical_hcqt import (
    BITTNER_RATIOS,
    CanonicalHCQT,
)


def small_hcqt() -> CanonicalHCQT:
    return CanonicalHCQT(
        sample_rate=8_000,
        hop_length=128,
        fmin=55.0,
        bins_per_octave=12,
        n_octaves=3,
        ratios=(0.5, 1, 2, 3),
    )


def test_bittner_defaults_and_frequency_alignment():
    model = CanonicalHCQT()
    assert model.ratios == BITTNER_RATIOS
    assert model.n_bins == 360
    assert model.hop_length / model.sample_rate == pytest.approx(0.010667, abs=1e-6)

    frequencies = model.center_frequencies()
    fundamental = frequencies[model.ratios.index(1.0)]
    for channel, ratio in enumerate(model.ratios):
        torch.testing.assert_close(frequencies[channel], ratio * fundamental)


def test_shapes_and_gradient():
    model = small_hcqt()
    audio = torch.randn(2, 1, 4_096, requires_grad=True)
    complex_hcqt = model.complex_hcqt(audio)
    magnitude = model(audio)
    conv_input = model.conv2d_input(audio)

    assert complex_hcqt.shape[:3] == (2, 4, 36)
    assert complex_hcqt.shape[-1] == 2
    assert magnitude.shape == complex_hcqt.shape[:-1]
    assert conv_input.shape == (2, 4, magnitude.shape[-1], 36)

    magnitude.mean().backward()
    assert audio.grad is not None
    assert torch.isfinite(audio.grad).all()


def test_harmonic_tone_aligns_at_same_candidate_bin():
    model = small_hcqt()
    target_bin = 12
    f0 = model.fmin * 2 ** (target_bin / model.bins_per_octave)
    time = torch.arange(8_000) / model.sample_rate

    # Isolate each sinusoid when checking the transform geometry. In a full
    # harmonic mixture, stronger lower partials also appear at other bins in
    # every CQT channel, so a channel's global maximum need not be the aligned
    # candidate bin even though the intended harmonic is correctly aligned.
    for ratio in (1.0, 2.0, 3.0):
        audio = torch.sin(2 * torch.pi * ratio * f0 * time).reshape(1, 1, -1)
        magnitude = model(audio)[0].mean(dim=-1)
        channel = model.ratios.index(ratio)
        peak_bin = int(magnitude[channel].argmax())
        assert abs(peak_bin - target_bin) <= 1


def test_rejects_configuration_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        CanonicalHCQT(
            sample_rate=8_000,
            fmin=100.0,
            bins_per_octave=24,
            n_octaves=6,
            ratios=(1, 5),
        )
