"""Canonical multi-CQT HCQT introduced by Bittner et al. (ISMIR 2017).

Each harmonic channel is an independent CQT with minimum frequency
``ratio * fmin``. Because all channels share the same bins-per-octave, number
of octaves, and hop size, bin ``k`` in channel ``h`` measures exactly ``h``
times the frequency measured by bin ``k`` in the fundamental channel.
"""

from __future__ import annotations

import math
from typing import Sequence, Tuple

import torch
from torch import nn


BITTNER_RATIOS: Tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 4.0, 5.0)


class CanonicalHCQT(nn.Module):
    """Compute aligned magnitude HCQT channels using separate CQT layers.

    The defaults reproduce the input representation described in Section 3.1
    of Bittner et al., *Deep Salience Representations for F0 Estimation in
    Polyphonic Music* (ISMIR 2017), except that ``sample_rate`` is explicit.

    ``forward`` returns magnitude with shape ``[B, H, F, T]``. This matches
    the paper's harmonic-channel interpretation and can be converted to a
    PyTorch Conv2d layout ``[B, H, T, F]`` with :meth:`conv2d_input`.
    """

    def __init__(
        self,
        sample_rate: int = 24_000,
        hop_length: int = 256,
        fmin: float = 32.7,
        bins_per_octave: int = 60,
        n_octaves: int = 6,
        ratios: Sequence[float] = BITTNER_RATIOS,
        pad_mode: str = "constant",
        match_base_grid: bool = False,
    ) -> None:
        super().__init__()
        if sample_rate <= 0 or hop_length <= 0 or fmin <= 0:
            raise ValueError("sample_rate, hop_length, and fmin must be positive.")
        if bins_per_octave <= 0 or n_octaves <= 0:
            raise ValueError("bins_per_octave and n_octaves must be positive.")
        ratios = tuple(float(ratio) for ratio in ratios)
        if not ratios or any(ratio <= 0 for ratio in ratios):
            raise ValueError("At least one positive HCQT ratio is required.")

        self.sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.fmin = float(fmin)
        self.bins_per_octave = int(bins_per_octave)
        self.n_octaves = int(n_octaves)
        self.n_bins = self.bins_per_octave * self.n_octaves
        self.ratios = ratios

        # Direct HCQT uses Bittner et al. (ISMIR 2017, §3.1) with a per-ratio upper
        # limit. Match the fractional gather's valid region before zero padding.
        if match_base_grid and min(ratios) < 1:
            raise ValueError("Matching the base grid requires ratios >= 1")
        self.valid_bins = tuple(
            self.n_bins - math.ceil(self.bins_per_octave * math.log2(r))
            if match_base_grid else self.n_bins for r in ratios
        )
        if min(self.valid_bins) <= 0:
            raise ValueError("Ratio lies outside the base grid")
        maximum_center = max(
            r * self.fmin * 2 ** ((n - 1) / self.bins_per_octave)
            for r,n in zip(ratios,self.valid_bins)
        )
        if maximum_center >= self.sample_rate / 2:
            raise ValueError(
                "The highest HCQT center frequency reaches Nyquist: "
                f"{maximum_center:.1f} Hz >= {self.sample_rate / 2:.1f} Hz. "
                "Increase sample_rate or reduce fmin, ratios, or n_octaves."
            )

        try:
            from nnAudio import features
        except ImportError as error:  # pragma: no cover - environment dependent
            raise ImportError("CanonicalHCQT requires nnAudio.") from error

        self.cqt_layers = nn.ModuleList(
            features.cqt.CQT2010v2(
                sr=self.sample_rate,
                hop_length=self.hop_length,
                fmin=self.fmin * ratio,
                n_bins=count,
                bins_per_octave=self.bins_per_octave,
                output_format="Complex",
                pad_mode=pad_mode,
                verbose=False,
            )
            for ratio, count in zip(self.ratios, self.valid_bins)
        )

    def complex_hcqt(self, audio: torch.Tensor) -> torch.Tensor:
        """Return real/imaginary HCQT with shape ``[B,H,F,T,2]``."""
        self._validate_audio(audio)
        channels = [
            torch.nn.functional.pad(layer(audio), (0,0,0,0,0,self.n_bins-count))
            for layer,count in zip(self.cqt_layers,self.valid_bins)
        ]
        frame_counts = {channel.shape[2] for channel in channels}
        if len(frame_counts) != 1:
            raise RuntimeError(
                "HCQT channels produced different frame counts; all CQT settings "
                "except fmin must be identical."
            )
        return torch.stack(channels, dim=1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        """Return magnitude HCQT with shape ``[B,H,F,T]``."""
        complex_hcqt = self.complex_hcqt(audio)
        return torch.linalg.vector_norm(complex_hcqt, dim=-1)

    def conv2d_input(self, audio: torch.Tensor) -> torch.Tensor:
        """Return harmonic channels in Conv2d layout ``[B,H,T,F]``."""
        return self(audio).transpose(-1, -2).contiguous()

    def center_frequencies(self) -> torch.Tensor:
        """Return analytic center frequencies with shape ``[H,F]``."""
        bins = torch.arange(self.n_bins, dtype=torch.float64)
        base = self.fmin * 2 ** (bins / self.bins_per_octave)
        ratios = torch.tensor(self.ratios, dtype=torch.float64).unsqueeze(1)
        return ratios * base.unsqueeze(0)

    @staticmethod
    def _validate_audio(audio: torch.Tensor) -> None:
        if audio.ndim != 3:
            raise ValueError("Expected audio shape [batch, channels, samples].")
        if audio.shape[1] != 1:
            raise ValueError("CanonicalHCQT currently expects mono audio.")
        if not audio.is_floating_point():
            raise TypeError("Audio must be a floating-point tensor.")


__all__ = ["BITTNER_RATIOS", "CanonicalHCQT"]
