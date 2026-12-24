"""Gathered or direct harmonic stacking with a learned projection per resolution."""

from functools import partial
from typing import Any, Mapping

import torch
from torch import nn

from ..representations.canonical_hcqt import CanonicalHCQT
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
        self.harmonic_mixer = nn.Conv2d(2 * len(alignment.ratios), out_channels=2, kernel_size=1, bias=False)
        # A 1x1 filter reads all 2H values at one bin and frame. It learns
        # two features, never a waveform. Only at reset are they exactly H1.
        self.reset_mixer()
        if alignment.mode == "direct":
            # H1 already has a filter bank in the baseline. Construct only H2–H8.
            self.extra_cqts = CanonicalHCQT(
                sample_rate=2*config.sampling_rate, hop_length=hop_length,
                n_octaves=n_octaves, bins_per_octave=bins_per_octave,
                ratios=alignment.ratios[1:], match_base_grid=True,
            )

    @torch.no_grad()
    def reset_mixer(self) -> None:
        """Pass through the real and imaginary components of the unshifted CQT."""
        weight = self.harmonic_mixer.weight
        first = 2 * self.alignment.ratios.index(1.0)
        weight.zero_()
        weight[0, first, 0, 0] = weight[1, first + 1, 0, 0] = 1

    def forward(self, audio: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if self.alignment.mode == "direct":
            waveform = self.prepare_audio(audio)
            base = self.cqt_transform(waveform).unsqueeze(1)
            extra = self.extra_cqts.complex_hcqt(waveform)
            aligned = torch.cat([base, extra], dim=1).permute(0,1,4,3,2)
        else:
            cqt = self.compute_cqt(audio)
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
        if isinstance(representation_config, Mapping) and representation_config.get("type") == "direct_hcqt":
            ratios = tuple(float(r) for r in representation_config["ratios"])
            if ratios != tuple(range(1,9)):
                raise ValueError("Direct HCQT experiment requires ratios 1 through 8")
            alignment = Alignment("direct", ratios)
        else:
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
            if hasattr(scale, "extra_cqts"):
                # The baseline has no H2–H8 filter buffers to copy.
                state.update(scale.extra_cqts.state_dict(prefix=f"discriminators.{i}.extra_cqts."))
        self.load_state_dict(state, strict=True)
