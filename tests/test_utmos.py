"""Offline UTMOS interface tests. No downloads or actual model inference."""
import pytest
import torch

pytest.importorskip("pystoi")
from harmonic_codec.evaluation import perceptual


def test_speechmos_interface(monkeypatch):
    calls = []

    class Predictor(torch.nn.Module):
        def forward(self, wave, sr):
            assert not self.training and not torch.is_grad_enabled()
            assert wave.shape == (1, 24000) and wave.dtype == torch.float32
            assert sr == 24000
            return torch.tensor([3.5])

    def load(repo, model, **kwargs):
        calls.append((repo, model))
        return Predictor()

    monkeypatch.setattr(torch.hub, "load", load)
    perceptual._load_utmos.cache_clear()
    try:
        for _ in range(2):
            assert perceptual.utmos(torch.ones(24000), 24000) == 3.5
        assert calls == [("tarepan/SpeechMOS:v1.2.0", "utmos22_strong")]
    finally:
        perceptual._load_utmos.cache_clear()


def test_utmos_rejects_stereo_before_loading():
    with pytest.raises(ValueError, match="mono"):
        perceptual.utmos(torch.ones(2, 24000), 24000)
