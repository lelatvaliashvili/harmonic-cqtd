"""Train the local BigVGAN pilot in a fresh output directory."""
import argparse
from pathlib import Path

from harmonic_codec.training.training import resolve, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--until", type=int)
    args = parser.parse_args()
    train(*resolve(args.config), args.out, args.resume, args.until)


if __name__ == "__main__":
    main()
