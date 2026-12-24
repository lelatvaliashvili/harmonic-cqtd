"""Multi-scale sub-band CQT discriminator baseline.

follows the official MS-SB-CQTD implementation from Gu
et al. (ICASSP 2024): upsample, compute a complex CQT, process each octave with
an independent convolution, concatenate the octaves, and apply a shared CNN.

The CQT's final axis contains real and imaginary components.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import torch
from torch import nn
from torch.nn.utils import weight_norm
from torchaudio.transforms import Resample


@dataclass(frozen=True)
class MSSBCQTDConfig:
    sampling_rate: int = 24_000
    filters: int = 128
    max_filters: int = 1024
    filters_scale: int = 1
    dilations: tuple[int, ...] = (1, 2, 4)
    in_channels: int = 1
    out_channels: int = 1
    hop_lengths: tuple[int, ...] = (512, 256, 256)
    n_octaves: tuple[int, ...] = (9, 9, 9)
    bins_per_octave: tuple[int, ...] = (24, 36, 48)
    normalize_volume: bool = False

    def __post_init__(self) -> None:
        positive_scalars = {
            "sampling_rate": self.sampling_rate,
            "filters": self.filters,
            "max_filters": self.max_filters,
            "filters_scale": self.filters_scale,
            "in_channels": self.in_channels,
            "out_channels": self.out_channels,
        }
        for name, value in positive_scalars.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}.")

        scale_count = len(self.hop_lengths)
        if scale_count == 0:
            raise ValueError("At least one CQT scale is required.")
        if len(self.n_octaves) != scale_count or len(self.bins_per_octave) != scale_count:
            raise ValueError(
                "hop_lengths, n_octaves, and bins_per_octave must have equal length."
            )

        sequences = {
            "dilations": self.dilations,
            "hop_lengths": self.hop_lengths,
            "n_octaves": self.n_octaves,
            "bins_per_octave": self.bins_per_octave,
        }
        for name, values in sequences.items():
            if not values or any(value <= 0 for value in values):
                raise ValueError(f"Every {name} value must be positive.")

        if self.max_filters < self.filters:
            raise ValueError("max_filters must be greater than or equal to filters.")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "MSSBCQTDConfig":
        """Build a config from YAML-like values while ignoring metadata keys."""
        fields = cls.__dataclass_fields__
        converted: dict[str, Any] = {}
        for key, value in values.items():
            if key not in fields:
                continue
            if key in {"dilations", "hop_lengths", "n_octaves", "bins_per_octave"}:
                value = tuple(int(item) for item in value)
            converted[key] = value
        return cls(**converted)


def _same_padding(
    kernel_size: tuple[int, int], dilation: tuple[int, int] = (1, 1)
) -> tuple[int, int]:
    return tuple(((size - 1) * rate) // 2 for size, rate in zip(kernel_size, dilation))


class DiscriminatorCQT(nn.Module):
    """One CQT resolution of MS-SB-CQTD."""

    def __init__(
        self,
        config: MSSBCQTDConfig,
        hop_length: int,
        n_octaves: int,
        bins_per_octave: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.hop_length = int(hop_length)
        self.n_octaves = int(n_octaves)
        self.bins_per_octave = int(bins_per_octave)
        self.kernel_size = (3, 9)
        self.stride = (1, 2)

        if min(self.hop_length, self.n_octaves, self.bins_per_octave) <= 0:
            raise ValueError("Scale parameters must be positive.")

        try:
            from nnAudio import features
        except ImportError as error:  # pragma: no cover
            raise ImportError(
                "MS-SB-CQTD requires nnAudio. Install the project dependencies."
            ) from error

        self.resample = Resample(
            orig_freq=config.sampling_rate, new_freq=config.sampling_rate * 2
        )
        self.cqt_transform = features.cqt.CQT2010v2(
            sr=config.sampling_rate * 2,
            hop_length=self.hop_length,
            n_bins=self.n_octaves * self.bins_per_octave,
            bins_per_octave=self.bins_per_octave,
            output_format="Complex",
            pad_mode="constant",
        )

        complex_channels = config.in_channels * 2
        self.conv_pres = nn.ModuleList(
            nn.Conv2d(
                complex_channels,
                complex_channels,
                kernel_size=self.kernel_size,
                padding=_same_padding(self.kernel_size),
            )
            for _ in range(self.n_octaves)
        )

        layers: list[nn.Module] = [
            nn.Conv2d(
                complex_channels,
                config.filters,
                kernel_size=self.kernel_size,
                padding=_same_padding(self.kernel_size),
            )
        ]
        in_channels = config.filters
        for index, dilation in enumerate(config.dilations):
            out_channels = min(
                (config.filters_scale ** (index + 1)) * config.filters,
                config.max_filters,
            )
            layers.append(
                weight_norm(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size=self.kernel_size,
                        stride=self.stride,
                        dilation=(dilation, 1),
                        padding=_same_padding(self.kernel_size, (dilation, 1)),
                    )
                )
            )
            in_channels = out_channels

        out_channels = min(
            (config.filters_scale ** (len(config.dilations) + 1)) * config.filters,
            config.max_filters,
        )
        layers.append(
            weight_norm(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=(3, 3),
                    padding=_same_padding((3, 3)),
                )
            )
        )
        self.convs = nn.ModuleList(layers)
        self.conv_post = weight_norm(
            nn.Conv2d(
                out_channels,
                config.out_channels,
                kernel_size=(3, 3),
                padding=_same_padding((3, 3)),
            )
        )
        self.activation = nn.LeakyReLU(0.1)

    def compute_cqt(self, audio: torch.Tensor) -> torch.Tensor:
        """Return ``[B, F, frames, 2]`` with real/imaginary components."""
        return self.cqt_transform(self.prepare_audio(audio))

    def prepare_audio(self, audio: torch.Tensor) -> torch.Tensor:
        """Share waveform preparation across all direct harmonic transforms."""
        self._validate_audio(audio)
        if self.config.normalize_volume:
            audio = audio - audio.mean(dim=-1, keepdim=True)
            audio = 0.8 * audio / (audio.abs().amax(dim=-1, keepdim=True) + 1e-9)
        return self.resample(audio)

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cqt = self.compute_cqt(audio)
        return self._forward_latent(cqt.permute(0, 3, 2, 1).contiguous())

    def _forward_latent(self, latent: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Apply the octave convolutions and shared CNN to [B,C,T,F]."""

        octave_features = []
        for octave, convolution in enumerate(self.conv_pres):
            start = octave * self.bins_per_octave
            stop = start + self.bins_per_octave
            octave_features.append(convolution(latent[..., start:stop]))
        latent = torch.cat(octave_features, dim=-1)

        feature_maps = []
        for convolution in self.convs:
            latent = self.activation(convolution(latent))
            feature_maps.append(latent)
        return self.conv_post(latent), feature_maps

    def _validate_audio(self, audio: torch.Tensor) -> None:
        if audio.ndim != 3:
            raise ValueError("Expected audio shape [batch, channels, samples].")
        if audio.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} audio channels, got {audio.shape[1]}."
            )
        if not audio.is_floating_point():
            raise TypeError("Audio must be a floating-point tensor.")


class MultiScaleSubbandCQTDiscriminator(nn.Module):
    def __init__(
        self,
        config: Optional[Union[MSSBCQTDConfig, Mapping[str, Any]]] = None,
        *,
        scale_factory: Callable[..., DiscriminatorCQT] = DiscriminatorCQT,
    ) -> None:
        super().__init__()
        if config is None:
            config = MSSBCQTDConfig()
        elif not isinstance(config, MSSBCQTDConfig):
            config = MSSBCQTDConfig.from_mapping(config)
        self.config = config
        scale_parameters: Sequence[tuple[int, int, int]] = zip(
            config.hop_lengths, config.n_octaves, config.bins_per_octave
        )
        self.discriminators = nn.ModuleList(
            scale_factory(config, hop, octaves, bins)
            for hop, octaves, bins in scale_parameters
        )

    def forward(
        self, audio: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[list[torch.Tensor]]]:
        scores, feature_maps = [], []
        for discriminator in self.discriminators:
            score, features = discriminator(audio)
            scores.append(score)
            feature_maps.append(features)
        return scores, feature_maps


__all__ = ["MSSBCQTDConfig", "DiscriminatorCQT", "MultiScaleSubbandCQTDiscriminator"]
