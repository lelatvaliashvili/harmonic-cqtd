"""Check the representation independently and together with the local baseline."""

from pathlib import Path

import pytest
import torch
import yaml

from harmonic_codec.discriminators import (
    MSSBCQTDConfig,
    MultiScaleHarmonicCQTD,
    MultiScaleSubbandCQTDiscriminator,
)
from harmonic_codec.representations import build_alignment


@pytest.mark.parametrize("mode,ratio", [("octave", 2), ("rounded", 3), ("fractional", 3)])
def test_alignment_on_frequency_ramp(mode, ratio):
    align = build_alignment(mode)
    cqt = torch.arange(72.0).view(1, 72, 1, 1).expand(-1, -1, -1, 2)
    aligned, mask = align(cqt, bins_per_octave=12)
    index = align.ratios.index(ratio)
    shift = 12 * torch.log2(torch.tensor(float(ratio)))
    if mode != "fractional":
        shift = shift.round()
    source = torch.arange(72) + shift
    torch.testing.assert_close(mask[index], source <= 71)
    torch.testing.assert_close(aligned[0, index, 0, 0], source.masked_fill(source > 71, 0))


@pytest.mark.parametrize("mode", ["rounded", "fractional"])
def test_negative_indices_are_masked(mode):
    align = build_alignment({"alignment": mode, "ratios": [0.5, 1]})
    aligned, mask = align(torch.ones(1, 24, 1, 2), bins_per_octave=12)
    assert not mask[0, :12].any() and mask[0, 12:].all()
    assert not aligned[:, 0, :, :, :12].any()


@pytest.mark.parametrize("experiment", ["octave_stack", "rounded_stack", "harmonic_stack"])
def test_initial_equivalence_and_mixer_update(experiment):
    root = Path(__file__).resolve().parents[1] / "configs" / "experiments"
    spec = yaml.safe_load((root / f"{experiment}.yaml").read_text())
    rep = yaml.safe_load((root / spec["representation"]).read_text())
    cfg = yaml.safe_load((root / spec["discriminator"]).read_text())
    cfg.update(filters=4, max_filters=8, dilations=[1])
    torch.manual_seed(7)
    baseline = MultiScaleSubbandCQTDiscriminator(cfg)
    model = MultiScaleHarmonicCQTD(cfg, representation_config=rep)
    model.initialize_from_baseline(baseline)
    x = torch.randn(1, 1, 8192, requires_grad=True)
    ref = baseline(x)
    result = model(x)
    torch.testing.assert_close(result, ref, rtol=0, atol=0)
    ref_grad, = torch.autograd.grad(sum(s.square().mean() for s in ref[0]), x)
    sum(s.square().mean() for s in result[0]).backward()
    torch.testing.assert_close(x.grad, ref_grad, rtol=1e-5, atol=1e-9)
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    weights = [scale.harmonic_mixer.weight for scale in model.discriminators]
    for w in weights:
        assert torch.isfinite(w.grad).all()
        assert w.grad[:, 2:].abs().sum() > 0
    torch.optim.Adam(weights, lr=1e-3).step()
    assert all(w[:, 2:].abs().sum() > 0 for w in weights)
    with torch.no_grad():
        updated = model(x)[0]
    assert all(not torch.equal(old, new) for old, new in zip(ref[0], updated))


def test_invalid_alignment():
    with pytest.raises(ValueError, match="alignment"):
        build_alignment("unknown")
    with pytest.raises(ValueError, match="powers"):
        build_alignment({"alignment": "octave", "ratios": [1, 3]})
    with pytest.raises(ValueError, match="ratio 1"):
        MultiScaleHarmonicCQTD(
            MSSBCQTDConfig(), representation_config={"alignment": "rounded", "ratios": [2]}
        )
