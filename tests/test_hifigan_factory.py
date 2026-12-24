"""Verify matching starts and the common paired interface with actual upstream modules."""

import hashlib
import pytest
import torch

pytest.importorskip("librosa")
from harmonic_cqtd.training.factory import build_models, build_spectral, load_experiment
from harmonic_cqtd.vocoders.hifigan_upstream import HIFIGAN_DIR

pytestmark = pytest.mark.skipif(
    not (HIFIGAN_DIR / "models.py").exists(), reason="Initialize HiFi-GAN submodule"
)


def fingerprint(module):
    result = hashlib.sha256()
    for tensor in module.state_dict().values():
        result.update(tensor.detach().contiguous().numpy().tobytes())
    return result.digest()


def test_matched_models_and_original_branches():
    real = torch.randn(1, 1, 8192)
    before = torch.get_rng_state()
    generator, branches = build_models(load_experiment("A"))
    assert torch.equal(before, torch.get_rng_state())
    expected = fingerprint(generator), fingerprint(branches["mpd"]), fingerprint(branches["msd"])
    with torch.no_grad():
        fake = generator(real)
        for name, count in (("mpd", 5), ("msd", 3), ("spectral", 3)):
            outputs = branches[name](real, fake)
            assert len(outputs) == 4 and all(len(values) == count for values in outputs)
            assert all(score.isfinite().all() for score in outputs[1])
    del generator, branches
    generator, branches = build_models(load_experiment("D"))
    assert set(branches) == {"mpd", "msd", "spectral"}
    assert expected == (
        fingerprint(generator),
        fingerprint(branches["mpd"]),
        fingerprint(branches["msd"]),
    )


def test_matched_cqt_outputs():
    real = torch.randn(1, 1, 4096)
    for variant in "ABCDE":
        config = load_experiment(variant)["spectral"]
        assert config["architecture"]["sampling_rate"] == 22050
        # A small scale keeps this regression test inexpensive on CPU.
        config["architecture"].update(
            filters=4,
            max_filters=8,
            hop_lengths=[128],
            n_octaves=[5],
            bins_per_octave=[12],
            dilations=[1],
        )
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(12)
            branch = build_spectral(config)
        fake = (real * 0.4).requires_grad_()
        outputs = branch(real, fake)
        if variant == "A":
            baseline = outputs
        else:
            torch.testing.assert_close(outputs, baseline)
        outputs[1][0].mean().backward()
        assert 0 < fake.grad.norm() < float("inf")
        if variant != "A":
            mixer = branch.discriminator.discriminators[0].harmonic_mixer
            assert mixer.weight.grad[:, 2:].abs().sum() > 0


def test_invalid_config():
    with pytest.raises(ValueError, match="Unknown experiment"):
        load_experiment("other")
    with pytest.raises(ValueError, match="Unknown experiment"):
        load_experiment("F")


def test_direct_hcqt_matches_fractional_support():
    from harmonic_cqtd.representations.harmonic_stack import fractional_harmonic_gather

    config = load_experiment("E")["spectral"]
    assert (
        config["representation"]["ratios"]
        == load_experiment("D")["spectral"]["representation"]["ratios"]
    )
    model = build_spectral(config).discriminator
    x = torch.randn(1, 1, 8192)
    for scale in model.discriminators:
        base = scale.compute_cqt(x)
        gathered, mask = fractional_harmonic_gather(base, scale.bins_per_octave)
        direct = scale.extra_cqts.complex_hcqt(scale.prepare_audio(x))
        assert torch.equal(direct.abs().sum((0, 3, 4)) > 0, mask[1:])
        assert direct.shape[3] == base.shape[2]
        assert not torch.allclose(direct[:, 1], gathered[:, 2].permute(0, 3, 2, 1))
