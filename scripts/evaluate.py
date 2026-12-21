"""Score aligned mono WAV reconstructions against one reference."""
import argparse
import csv
from pathlib import Path

from harmonic_codec.evaluation.audio import read
from harmonic_codec.evaluation.spectral import objective_metrics
from harmonic_codec.training.logger import RunLogger


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("estimates", type=Path, nargs="+")
    parser.add_argument("--speech", action="store_true", help="Include ESTOI")
    parser.add_argument("--utmos", action="store_true",
                        help="Predict speech MOS with --speech. First use may download code and weights.")
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if a.utmos and not a.speech:
        parser.error("--utmos requires --speech")
    rate, x = read(a.reference)
    rows = []
    for path in a.estimates:
        sr, y = read(path)
        if sr != rate:
            raise ValueError("Sample rates must match")
        scores = objective_metrics(x, y)
        if a.speech:
            from harmonic_codec.evaluation.perceptual import estoi, utmos
            scores["estoi"] = estoi(x, y, rate)
            if a.utmos:
                scores["utmos"] = utmos(y, rate)
        rows.append(dict(reference=a.reference, estimate=path, sample_rate=rate, **scores))
    a.out.mkdir(parents=True, exist_ok=False)
    with (a.out / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for i, row in enumerate(rows):
        print(row)
        with RunLogger(a.out / f"{i}_{row['estimate'].stem}") as log:
            log.scalars("validation", {k: row[k] for k in scores if row[k] is not None}, 0)


if __name__ == "__main__":
    main()
