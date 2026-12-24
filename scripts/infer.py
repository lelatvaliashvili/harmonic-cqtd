"""Reconstruct a waveform using a HiFi-GAN experiment checkpoint, without a dataset."""

import argparse
from pathlib import Path

from harmonic_cqtd.training.trainer import resolve_device
from harmonic_cqtd.vocoders.inference import load_generator, reconstruct_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    model, settings, step = load_generator(args.checkpoint, resolve_device(args.device))
    frames = reconstruct_file(model, args.input, args.output)
    print(
        "Run",
        settings["experiment"]["variant"],
        "step",
        step,
        "samples",
        frames,
        "Hz",
        model.h.sampling_rate,
        args.output,
    )


if __name__ == "__main__":
    main()
