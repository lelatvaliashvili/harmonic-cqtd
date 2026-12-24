"""A paired, per-category comparison of run_experiment evaluation reports."""

import argparse
import csv
from pathlib import Path

from harmonic_cqtd.evaluation.compare import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = list(compare(args.reports))

    if not rows:
        parser.error("No common valid measurements")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
