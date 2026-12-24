"""Speech intelligibility and optional predicted naturalness."""
from functools import lru_cache
import math
import warnings
import torch
from pystoi import stoi


def estoi(reference, estimate, sample_rate):
    """Extended STOI compares short-time speech envelope patterns for intelligibility"""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        try:
            return float(stoi(reference, estimate, sample_rate, extended=True))
        except RuntimeWarning as error:
            raise ValueError(f"ESTOI unavailable: {error}") from error


UTMOS_SOURCE = "tarepan/SpeechMOS:v1.2.0"
UTMOS_MODEL = "utmos22_strong"


@lru_cache(maxsize=1)
def _load_utmos():
    return torch.hub.load(UTMOS_SOURCE, UTMOS_MODEL, trust_repo="check").cpu().eval()


@torch.inference_mode()
def utmos(estimate, sample_rate):
    """Score one mono speech reconstruction. SpeechMOS resamples to 16 kHz."""
    wave = torch.as_tensor(estimate, dtype=torch.float32, device="cpu")
    if wave.ndim != 1 or not wave.numel() or sample_rate <= 0 or not torch.isfinite(wave).all():
        raise ValueError("UTMOS expects a finite mono waveform and positive sample rate")
    score = float(_load_utmos()(wave.unsqueeze(0), int(sample_rate)).item())
    if not math.isfinite(score):
        raise ValueError("Non-finite UTMOS prediction")
    return score
