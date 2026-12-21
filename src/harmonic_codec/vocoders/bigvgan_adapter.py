"""BigVGAN vocoder adapter using the pinned NVIDIA checkout."""
from dataclasses import dataclass
from functools import lru_cache
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3] / "external/BigVGAN"
REVISION = "7d2b454564a6c7d014227f635b7423881f14bdac"


@lru_cache
def upstream():
    if not (ROOT / "bigvgan.py").is_file():
        raise FileNotFoundError("Install external/BigVGAN per docs/bigvgan_smoke.md")
    rev = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()

    if rev != REVISION:
        raise ValueError(f"Expected BigVGAN {REVISION}, found {rev}")

    names = ("env", "meldataset", "utils", "activations", "bigvgan", "discriminators", "loss")
    modules = {}
    sys.path.insert(0, str(ROOT))
    try:
        for name in names:
            mod = importlib.import_module(name)
            if Path(mod.__file__).resolve() != ROOT / f"{name}.py":
                raise ImportError(f"Conflicting upstream module {name}. Use a fresh process.")
            modules[name] = mod
    finally:
        sys.path.remove(str(ROOT))
    return SimpleNamespace(**modules)


@dataclass
class VocoderOutput:
    reconstructed_audio: torch.Tensor


class BigVGANAdapter(nn.Module):
    """Condition the upstream generator on mels computed from mono audio."""

    def __init__(self, config):
        super().__init__()
        if config["name"] != "bigvgan_v2":
            raise ValueError("This runner expects the BigVGAN v2 vocoder")

        api = upstream()
        values = json.loads((ROOT / "configs" / config["upstream_config"]).read_text())
        values.update(config.get("generator_overrides", {}))

        self.h = api.env.AttrDict(values)

        if self.h.sampling_rate != 24000:
            raise ValueError("Expected 24 kHz")
        self.generator = api.bigvgan.BigVGAN(self.h, use_cuda_kernel=False)

    def forward(self, audio):
        length = audio.shape[-1]
        padded = F.pad(audio[:, 0], (0, -length % self.h.hop_size))
        mel = upstream().meldataset.get_mel_spectrogram(padded, self.h)
        return VocoderOutput(self.generator(mel)[..., :length])
