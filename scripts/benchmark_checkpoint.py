"""Reconstruct selected clips and report metrics for a local pilot checkpoint."""
import argparse
from pathlib import Path

from harmonic_codec.evaluation.benchmark_checkpoint import benchmark
from harmonic_codec.training.training import resolve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--utmos", action="store_true",
                        help="Score speech only. First use may download code and weights.")
    args = parser.parse_args()
    benchmark(*resolve(args.config), args.checkpoint, args.out, args.split, include_utmos=args.utmos)


if __name__ == "__main__":
    main()
