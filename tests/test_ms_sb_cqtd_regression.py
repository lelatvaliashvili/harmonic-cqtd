"""Ensure packaging changes do not alter the cleaned pre-migration baseline."""

import importlib.util
from pathlib import Path

import torch

from harmonic_codec.discriminators.ms_sb_cqtd import DiscriminatorCQT, MSSBCQTDConfig


def test_outputs_match_frozen_legacy_prototype_exactly():
    legacy_path = (
        Path(__file__).parents[1]
        / "archive"
        / "legacy"
        / "discriminator_cqt_baseline.py"
    )
    specification = importlib.util.spec_from_file_location("legacy_cqtd", legacy_path)
    legacy_module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(legacy_module)

    legacy_config = legacy_module.baseline_defaults()
    legacy_config.update(
        {
            "sampling_rate": 8_000,
            "cqtd_filters": 4,
            "cqtd_max_filters": 16,
            "cqtd_filters_scale": 2,
            "cqtd_dilations": [1, 2],
        }
    )
    package_config = MSSBCQTDConfig(
        sampling_rate=8_000,
        filters=4,
        max_filters=16,
        filters_scale=2,
        dilations=(1, 2),
        hop_lengths=(128,),
        n_octaves=(5,),
        bins_per_octave=(12,),
    )
    legacy = legacy_module.DiscriminatorCQT(legacy_config, 128, 5, 12).eval()
    packaged = DiscriminatorCQT(package_config, 128, 5, 12).eval()
    legacy.load_state_dict(packaged.state_dict(), strict=True)

    waveform = torch.randn(1, 1, 4_096)
    with torch.no_grad():
        legacy_score, legacy_features = legacy(waveform)
        packaged_score, packaged_features = packaged(waveform)

    torch.testing.assert_close(legacy_score, packaged_score, rtol=0, atol=0)
    assert len(legacy_features) == len(packaged_features)
    for legacy_feature, packaged_feature in zip(legacy_features, packaged_features):
        torch.testing.assert_close(legacy_feature, packaged_feature, rtol=0, atol=0)
