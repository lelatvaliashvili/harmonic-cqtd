#Log-mel spectrograms for HiFi-GAN conditioning and reconstruction loss.
# Adapted from Jungil Kong's HiFi-GAN, MIT license (see LICENSE.hifigan).
# https://github.com/jik876/hifi-gan/blob/4769534d45265d52a904b850da5a622601885777/meldataset.py#L49-L71

import librosa
import torch
from torch import nn
from torch.nn import functional as F

class MelSpectrogram(nn.Module):
    def __init__(self, h, fmax):
        super().__init__()
        self.n_fft = h.n_fft
        self.hop_size = h.hop_size
        self.win_size = h.win_size
        self.padding = (h.n_fft - h.hop_size) // 2

        # fmax = 8000 Hz for the generator input. For the loss, None means Nyquist.
        mel_basis = librosa.filters.mel(
            sr=h.sampling_rate,
            n_fft=h.n_fft,
            n_mels=h.num_mels,
            fmin=h.fmin,
            fmax=fmax,
        )
        # Both tensors move with the model to the GPU, but neither is learned.
        self.register_buffer("window", torch.hann_window(h.win_size))
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis))

    def forward(self, audio):
        if audio.ndim != 3 or audio.shape[1] != 1:
            raise ValueError("Expected mono audio [batch, 1, samples]")
        if audio.size(-1) <= self.padding:
            raise ValueError(f"Reflection padding needs more than {self.padding} samples")

        # For V2, 8192 samples + 384 on each side give exactly 32 STFT frames.
        padded = F.pad(audio, (self.padding, self.padding), mode="reflect")
        spec = torch.stft(
            padded.squeeze(1),
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.win_size,
            window=self.window,
            center=False,
            return_complex=True,
        )
        magnitude = torch.sqrt(spec.real.square() + spec.imag.square() + 1e-9)
        mel = self.mel_basis @ magnitude
        return torch.log(mel.clamp_min(1e-5))
