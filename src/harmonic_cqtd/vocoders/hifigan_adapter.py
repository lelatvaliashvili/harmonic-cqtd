"""Original waveform [B, 1, T] -> log-mel [B, 80, frames] -> generated waveform [B, 1, T].

The trainer handles the discriminators, losses, optimizers and backpropagation.
"""

import json
import math
from types import SimpleNamespace

from torch import nn
from torch.nn import functional as F

from ..representations.mel import MelSpectrogram
from .hifigan_upstream import ROOT_DIR, load_hifigan_models


def load_hifigan_config(config):
    if config.get("name", "hifigan_v2") != "hifigan_v2" or config.get("pretrained", False):
        raise ValueError("This adapter initializes HiFi-GAN V2 without pretrained weights")

    config_path = ROOT_DIR / config["upstream_config"]
    with config_path.open() as config_file:
        params = json.load(config_file)

    overrides = config.get("overrides", {})
    unknown = overrides.keys() - params.keys()

    if unknown:
        raise ValueError(f"Unknown HiFi-GAN overrides: {sorted(unknown)}")
    params.update(overrides)
    h = SimpleNamespace(**params)  # for access to the attributes such as h.hop_size etc.

    # One mel frame must expand to exactly one hop of waveform samples.
    if math.prod(h.upsample_rates) != h.hop_size:
        raise ValueError("The generator upsampling factor must match the mel hop_size")
    if h.num_mels != 80:
        raise ValueError("The official Generator input convolution expects 80 mel bands")
    return h


class HiFiGANAdapter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.h = load_hifigan_config(config)
        self.mel_transform = MelSpectrogram(self.h, fmax=self.h.fmax)
        self.generator = load_hifigan_models().Generator(self.h)

    def compute_mel(self, audio):
        """Compute conditioning features for mono waveforms at self.h.sampling_rate."""
        return self.mel_transform(audio)

    def synthesize(self, mel):
        """Generate one hop of audio per mel frame."""
        return self.generator(mel)

    def forward(self, audio):
        # Pad to a complete hop before computing mels, then remove only that extra tail.
        length = audio.size(-1)
        padding = (-length) % self.h.hop_size
        if padding:
            audio = F.pad(audio, (0, padding))
        generated = self.synthesize(self.compute_mel(audio))
        return generated[..., :length]
