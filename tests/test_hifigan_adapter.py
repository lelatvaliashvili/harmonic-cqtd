"""Check the real V2 architecture and its two mel transforms on CPU."""

import runpy

import pytest
import torch
import yaml

librosa = pytest.importorskip("librosa")
from harmonic_cqtd.vocoders.hifigan_adapter import HiFiGANAdapter, load_hifigan_config
from harmonic_cqtd.vocoders.hifigan_upstream import ROOT_DIR, HIFIGAN_DIR
from harmonic_cqtd.representations.mel import MelSpectrogram

pytestmark = pytest.mark.skipif(
    not (HIFIGAN_DIR / "models.py").exists(), reason="Initialize HiFi-GAN submodule"
)


@pytest.fixture(scope="module")
def model():
    config = yaml.safe_load((ROOT_DIR / "configs/models/vocoders/hifigan_v2.yaml").read_text())
    return HiFiGANAdapter(config)


def test_reference_mels(model, monkeypatch):
    # Run the original function, adapting only the two obsolete API signatures.
    reference = runpy.run_path(str(HIFIGAN_DIR / "meldataset.py"))["mel_spectrogram"]
    monkeypatch.setitem(
        reference.__globals__,
        "librosa_mel_fn",
        lambda sr, n, k, lo, hi: librosa.filters.mel(sr=sr, n_fft=n, n_mels=k, fmin=lo, fmax=hi),
    )
    stft = torch.stft
    monkeypatch.setattr(torch, "stft", lambda *a, **kw: stft(*a, **{"return_complex": False, **kw}))
    h = model.h
    x = torch.rand(2, 1, 8192) * 2 - 1
    for cutoff in (h.fmax, h.fmax_for_loss):
        expected = reference(
            x[:, 0], h.n_fft, h.num_mels, h.sampling_rate, h.hop_size, h.win_size, h.fmin, cutoff
        )
        actual = MelSpectrogram(h, cutoff)(x)
        torch.testing.assert_close(actual, expected)


@torch.no_grad()
def test_shapes(model):
    audio = torch.randn(2, 1, 8192)
    mel = model.compute_mel(audio)
    assert mel.shape == (2, 80, 32)
    torch.testing.assert_close(model(audio), model.generator(mel))
    for length in (8192, 16000, 22050, 44100):
        x = torch.zeros(1, 1, length)
        y = model(x)
        assert y.shape == x.shape and torch.isfinite(y).all()


def test_loss_gradients(model):
    model.zero_grad(set_to_none=True)
    loss_mel = MelSpectrogram(model.h, model.h.fmax_for_loss)
    loss_mel(model(torch.randn(1, 1, 8192))).mean().backward()
    grads = [p.grad for p in model.generator.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_invalid_inputs(model):
    with pytest.raises(ValueError, match="mono"):
        model(torch.zeros(1, 2, 8192))
    with pytest.raises(ValueError, match="padding"):
        model(torch.zeros(1, 1, 100))
    with pytest.raises(ValueError, match="hop_size"):
        load_hifigan_config(
            {"upstream_config": "external/hifi-gan/config_v2.json", "overrides": {"hop_size": 128}}
        )
