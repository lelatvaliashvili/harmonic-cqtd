"""Structural, numerical, and signal smoke tests for the frozen baseline."""

import math

import pytest
import torch

from harmonic_codec.discriminators.ms_sb_cqtd import (
    DiscriminatorCQT,
    MSSBCQTDConfig,
    MultiScaleSubbandCQTDiscriminator,
)


def small_config(**overrides) -> MSSBCQTDConfig:
    values = {
        "sampling_rate": 8_000,
        "filters": 4,
        "max_filters": 16,
        "filters_scale": 2,
        "dilations": (1, 2),
        "hop_lengths": (128, 64),
        "n_octaves": (5, 5),
        "bins_per_octave": (12, 18),
    }
    values.update(overrides)
    return MSSBCQTDConfig(**values)


def test_configuration_mapping_and_validation():
    config = MSSBCQTDConfig.from_mapping(
        {
            "name": "ignored metadata",
            "sampling_rate": 16_000,
            "dilations": [1, 3],
            "hop_lengths": [128],
            "n_octaves": [6],
            "bins_per_octave": [12],
        }
    )
    assert config.sampling_rate == 16_000
    assert config.dilations == (1, 3)

    with pytest.raises(ValueError, match="equal length"):
        small_config(hop_lengths=(128, 64), n_octaves=(5,))
    with pytest.raises(ValueError, match="filters must be positive"):
        small_config(filters=0)
    with pytest.raises(ValueError, match="max_filters"):
        small_config(filters=32, max_filters=16)


def test_reference_architecture_contract():
    """Protect the layer contract copied from the official Amphion baseline."""
    config = small_config(hop_lengths=(128,), n_octaves=(5,), bins_per_octave=(12,))
    model = DiscriminatorCQT(config, 128, 5, 12)

    assert model.kernel_size == (3, 9)
    assert model.stride == (1, 2)
    assert len(model.conv_pres) == 5
    assert len(model.convs) == 1 + len(config.dilations) + 1
    assert all(tuple(layer.kernel_size) == (3, 9) for layer in model.conv_pres)
    assert [tuple(layer.dilation) for layer in model.convs[1:-1]] == [(1, 1), (2, 1)]
    assert [tuple(layer.stride) for layer in model.convs[1:-1]] == [(1, 2), (1, 2)]
    assert model.cqt_transform.n_bins == 5 * 12

    parameter_ids = [id(layer.weight) for layer in model.conv_pres]
    assert len(parameter_ids) == len(set(parameter_ids))


def test_cqt_shape_output_structure_and_gradients():
    torch.manual_seed(0)
    model = MultiScaleSubbandCQTDiscriminator(small_config())
    audio = torch.randn(2, 1, 4_096, requires_grad=True)

    cqt = model.discriminators[0].compute_cqt(audio)
    assert cqt.shape[0] == 2
    assert cqt.shape[1] == 5 * 12
    assert cqt.shape[-1] == 2  # real and imaginary components

    scores, feature_maps = model(audio)
    assert len(scores) == 2
    assert len(feature_maps) == 2
    assert all(score.ndim == 4 for score in scores)
    assert all(len(features) == 4 for features in feature_maps)

    sum(score.mean() for score in scores).backward()
    assert audio.grad is not None
    assert torch.isfinite(audio.grad).all()
    for scale in model.discriminators:
        for octave_convolution in scale.conv_pres:
            for parameter in octave_convolution.parameters():
                assert parameter.grad is not None
                assert torch.isfinite(parameter.grad).all()


@pytest.mark.parametrize("length", [3_999, 4_096, 8_000])
def test_variable_audio_lengths(length):
    config = small_config(hop_lengths=(128,), n_octaves=(5,), bins_per_octave=(12,))
    model = MultiScaleSubbandCQTDiscriminator(config)
    scores, feature_maps = model(torch.randn(1, 1, length))
    assert len(scores) == 1
    assert scores[0].numel() > 0
    assert all(torch.isfinite(value).all() for value in scores + feature_maps[0])


@pytest.mark.parametrize(
    "signal_name",
    ["silence", "noise", "impulse", "sine", "harmonic", "near_nyquist"],
)
def test_controlled_signals_are_numerically_stable(signal_name):
    config = small_config(hop_lengths=(128,), n_octaves=(5,), bins_per_octave=(12,))
    model = MultiScaleSubbandCQTDiscriminator(config)
    sample_count = 4_096
    time = torch.arange(sample_count) / config.sampling_rate

    if signal_name == "silence":
        signal = torch.zeros(sample_count)
    elif signal_name == "noise":
        signal = torch.randn(sample_count) * 0.1
    elif signal_name == "impulse":
        signal = torch.zeros(sample_count)
        signal[sample_count // 2] = 1.0
    elif signal_name == "sine":
        signal = torch.sin(2 * math.pi * 220 * time)
    elif signal_name == "harmonic":
        signal = sum(
            torch.sin(2 * math.pi * harmonic * 110 * time) / harmonic
            for harmonic in range(1, 6)
        )
    else:
        signal = torch.sin(2 * math.pi * 0.9 * (config.sampling_rate / 2) * time)

    scores, features = model(signal.view(1, 1, -1))
    tensors = scores + [item for scale in features for item in scale]
    assert all(torch.isfinite(tensor).all() for tensor in tensors)


def test_input_validation():
    config = small_config(hop_lengths=(128,), n_octaves=(5,), bins_per_octave=(12,))
    model = MultiScaleSubbandCQTDiscriminator(config)
    with pytest.raises(ValueError, match="shape"):
        model(torch.randn(1, 4_096))
    with pytest.raises(ValueError, match="channels"):
        model(torch.randn(1, 2, 4_096))
    with pytest.raises(TypeError, match="floating-point"):
        model(torch.ones(1, 1, 4_096, dtype=torch.int64))
