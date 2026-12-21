"""Discriminator architectures used in controlled codec experiments."""

from .harmonic_cqtd import HarmonicDiscriminatorCQT, MultiScaleHarmonicCQTD
from .ms_sb_cqtd import (
    DiscriminatorCQT,
    MSSBCQTDConfig,
    MultiScaleSubbandCQTDiscriminator,
)

__all__ = [
    "HarmonicDiscriminatorCQT",
    "MultiScaleHarmonicCQTD",
    "DiscriminatorCQT",
    "MSSBCQTDConfig",
    "MultiScaleSubbandCQTDiscriminator",
]
