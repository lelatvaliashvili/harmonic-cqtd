"""Evaluate aligned WAV pairs supplied in a CSV, or aggregate returned listening forms."""

import argparse
import csv
from pathlib import Path
import soundfile as sf
from harmonic_cqtd.evaluation.report import benchmark, listening_results
from harmonic_cqtd.training.logger import RunLogger, create_run


def pairs(path):
    with path.open() as stream:
        for row in csv.DictReader(stream):
            x, sr = sf.read(path.parent / row["reference"])
            y, rate = sf.read(path.parent / row["estimate"])
            if sr != rate:
                raise ValueError("Mismatched rates")
            yield row["id"], row["category"], x, y, sr, row.get("monophonic", "").lower() in (
                "true",
                "1",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pairs", type=Path)
    source.add_argument("--ratings", type=Path, nargs="+")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--step", type=int, default=0)
    args = parser.parse_args()
    if args.ratings:
        print(listening_results(args.directory, args.ratings))
    else:
        with RunLogger(create_run(args.directory, vars(args), args.pairs)) as logger:
            print(benchmark(logger, pairs(args.pairs), args.step, split=args.split))
