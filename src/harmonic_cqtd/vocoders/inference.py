"""Reconstruct local recordings with a trained HiFi-GAN V2 generator."""

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from .hifigan_adapter import HiFiGANAdapter


def load_generator(checkpoint, device="cpu", expected_dataset_id=None):
    """Load either a training checkpoint or a smaller generator export."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    settings = state["settings"]
    if "dataset_id" not in settings and "study" in settings:
        settings["dataset_id"] = settings.pop("study")
    if expected_dataset_id is not None and settings["dataset_id"] != expected_dataset_id:
        raise ValueError("Checkpoint dataset mismatch")
    experiment = settings["experiment"]
    generator = HiFiGANAdapter(experiment["generator"])
    if generator.h.sampling_rate != experiment["sampling_rate"]:
        raise ValueError("Generator sample rate differs from checkpoint")
    generator.load_state_dict(state["generator"])
    generator.to(device).eval()
    return generator, settings, state["step"]


@torch.inference_mode()
def reconstruct_file(generator, source, destination):
    """Process one complete recording using the experiment's mono and gain conventions."""
    destination = Path(destination)
    if destination.suffix.lower() != ".wav":
        raise ValueError("Choose a .wav output path")
    data, rate = sf.read(source, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if not mono.size or not np.isfinite(mono).all():
        raise ValueError("Expected finite, nonempty audio")
    peak = float(np.abs(mono).max())
    target = generator.h.sampling_rate
    if rate != target:
        mono = soxr.resample(mono, rate, target, quality="HQ")
    length = len(mono)
    if not length:
        raise ValueError("Input too short to resample")
    if peak:
        mono *= 0.95 / peak
        # Reflection padding in the mel transform needs enough input samples.
        if length < generator.h.n_fft:
            mono = np.pad(mono, (0, generator.h.n_fft - length))
        device = next(generator.parameters()).device
        x = torch.from_numpy(mono).view(1, 1, -1).to(device)
        output = generator(x)[0, 0, :length].cpu().numpy()
    else:
        output = mono
    if output.size != length or not np.isfinite(output).all():
        raise ValueError("Invalid generator output")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with destination.open("xb") as stream:
        sf.write(stream, output, target, format="WAV", subtype="FLOAT")
    return length
