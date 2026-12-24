"""Check the baseline against an explicit octave-by-octave forward pass."""

import torch

from harmonic_cqtd.discriminators.ms_sb_cqtd import DiscriminatorCQT, MSSBCQTDConfig


@torch.no_grad()
def test_baseline_scores_and_features():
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
    model = DiscriminatorCQT(package_config, 128, 5, 12).eval()
    waveform = torch.randn(1, 1, 4096)
    score, features = model(waveform)

    # Reconstruct the original signal path independently of the alignment helpers.
    cqt = model.cqt_transform(model.resample(waveform))
    channels = torch.stack((cqt[..., 0], cqt[..., 1]), dim=1).transpose(2, 3).contiguous()
    octaves = channels.split(12, dim=-1)
    assert len(octaves) == len(model.conv_pres) == 5
    x = torch.cat([layer(band) for layer, band in zip(model.conv_pres, octaves)], dim=-1)
    assert len(features) == len(model.convs)
    for layer, actual in zip(model.convs, features):
        x = model.activation(layer(x))
        torch.testing.assert_close(actual, x, rtol=0, atol=0)
    torch.testing.assert_close(score, model.conv_post(x), rtol=0, atol=0)
