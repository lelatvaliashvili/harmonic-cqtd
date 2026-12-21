"""Single-CQT harmonic stacking with a learned projection per resolution."""

from functools import partial
from typing import Any, Mapping

import torch
from torch import nn

from ..representations.alignment import Alignment, build_alignment
from ..representations.harmonic_stack import flatten_harmonic_channels
from .ms_sb_cqtd import DiscriminatorCQT, MSSBCQTDConfig, MultiScaleSubbandCQTDiscriminator


class HarmonicDiscriminatorCQT(DiscriminatorCQT):
    def __init__(
        self, config: MSSBCQTDConfig, hop_length: int, n_octaves: int,
        bins_per_octave: int, *, alignment: Alignment,
    ):
        if config.in_channels != 1:
            raise ValueError("Harmonic CQTD expects mono waveforms")
        if 1.0 not in alignment.ratios:
            raise ValueError("Identity initialization requires ratio 1")
        super().__init__(config, hop_length, n_octaves, bins_per_octave)
        self.alignment = alignment
        self.harmonic_mixer = nn.Conv2d(2 * len(alignment.ratios), 2, 1, bias=False)
        self.reset_mixer()

    @torch.no_grad()
    def reset_mixer(self) -> None:
        """Pass through the real and imaginary components of the unshifted CQT."""
        weight = self.harmonic_mixer.weight
        first = 2 * self.alignment.ratios.index(1.0)
        weight.zero_()
        weight[0, first, 0, 0] = weight[1, first + 1, 0, 0] = 1

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        cqt = self.compute_cqt(audio)
        # Gather already zeroes invalid bins. The mask is available for diagnostics.
        aligned, _ = self.alignment(cqt, bins_per_octave=self.bins_per_octave)
        latent = self.harmonic_mixer(flatten_harmonic_channels(aligned))
        return self._forward_latent(latent)


class MultiScaleHarmonicCQTD(MultiScaleSubbandCQTDiscriminator):
    def __init__(
        self,
        config: MSSBCQTDConfig | Mapping[str, Any] | None = None,
        *,
        representation_config: Mapping[str, Any] | str,
    ):
        if isinstance(config, Mapping):
            if config.get("harmonic_mixing", "pointwise_projection") != "pointwise_projection":
                raise ValueError("Only pointwise_projection mixing is supported")
        alignment = build_alignment(representation_config)
        super().__init__(config, scale_factory=partial(HarmonicDiscriminatorCQT, alignment=alignment))

    def initialize_from_baseline(self, baseline: MultiScaleSubbandCQTDiscriminator) -> None:
        """Copy the matching baseline and restore identity mixing before training."""
        if self.config != baseline.config:
            raise ValueError("Baseline and harmonic discriminator configs must match")
        for scale in self.discriminators:
            scale.reset_mixer()
        state = baseline.state_dict()
        for i, scale in enumerate(self.discriminators):
            state[f"discriminators.{i}.harmonic_mixer.weight"] = scale.harmonic_mixer.weight
        self.load_state_dict(state, strict=True)
