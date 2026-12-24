"""Build the HiFi-GAN generator and paired discriminator configurations for each experiment run."""

from pathlib import Path

import torch
from torch import nn
import yaml

from ..discriminators.adapters import PairedDiscriminatorAdapter
from ..discriminators.harmonic_cqtd import MultiScaleHarmonicCQTD
from ..discriminators.ms_sb_cqtd import MultiScaleSubbandCQTDiscriminator
from ..vocoders.hifigan_adapter import HiFiGANAdapter, load_hifigan_config
from ..vocoders.hifigan_upstream import ROOT_DIR, load_hifigan_models

DEFAULT_CONFIG = ROOT_DIR / "configs/experiments/hifigan_v2.yaml"


def load_experiment(variant, path=DEFAULT_CONFIG, *, seed=None):
    """Resolve YAML references relative to the experiment file, not the working directory."""
    path = Path(path)
    config = yaml.safe_load(path.read_text())

    def read(relative_path):
        return yaml.safe_load((path.parent / relative_path).read_text())

    if variant not in config["variants"]:
        raise ValueError(f"Unknown experiment {variant}. Choose from {list(config['variants'])}")
    selected = config["variants"][variant]
    generator = read(config["generator"])
    rate = config["sampling_rate"]

    if rate != load_hifigan_config(generator).sampling_rate:
        raise ValueError("Generator and experiment sampling rates must match")
    if config["waveform_branches"] != ["mpd", "msd"]:
        raise ValueError("This experiment requires MPD and MSD in every run")
    if selected is None:
        raise ValueError("Every experiment run requires a CQT representation")
    architecture = read(config["cqt_architecture"])
    if architecture["name"] != "ms_sb_cqtd":
        raise ValueError("Expected the plain MS-SB-CQTD architecture")
    architecture["sampling_rate"] = rate
    spectral = dict(architecture=architecture, representation=read(selected))

    return dict(
        variant=variant,
        seed=config["seed"] if seed is None else seed,
        sampling_rate=rate,
        generator=generator,
        waveform_branches=config["waveform_branches"],
        spectral=spectral,
    )


def build_spectral(config):
    """Wrap each CQT variant in the same paired interface as MPD and MSD."""
    architecture = config["architecture"]
    representation = config["representation"]

    # Construct the same baseline first in every CQT run to ensure that mixer layer does not consume random draws and change the later convolution weights.
    baseline = MultiScaleSubbandCQTDiscriminator(architecture)
    if representation["type"] == "cqt":
        return PairedDiscriminatorAdapter(baseline)
    if representation["type"] not in ("single_cqt_gather", "direct_hcqt"):
        raise ValueError(f"Unsupported representation: {representation['type']}")
    harmonic = MultiScaleHarmonicCQTD(architecture, representation_config=representation)
    harmonic.initialize_from_baseline(baseline)
    return PairedDiscriminatorAdapter(harmonic)


def build_models(config, device="cpu"):
    """Return a fresh generator and named branches. Move them before creating optimizers."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(config["seed"])
        generator = HiFiGANAdapter(config["generator"])
        # Official HiFi-GAN MPD by Kong et al., external/hifi-gan/models.py:164.
        mpd = load_hifigan_models().MultiPeriodDiscriminator()
        # Official HiFi-GAN MSD by Kong et al., external/hifi-gan/models.py:219.
        msd = load_hifigan_models().MultiScaleDiscriminator()
        branches = nn.ModuleDict({"mpd": mpd, "msd": msd})
        branches["spectral"] = build_spectral(config["spectral"])
    return generator.to(device), branches.to(device)
