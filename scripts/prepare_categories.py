"""Create a reproducible manifest without copying audio or changing mini30."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import yaml
from harmonic_cqtd.data.categories import select_categories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/categories.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--categories", nargs="+")
    limits = parser.add_mutually_exclusive_group()
    limits.add_argument("--all", action="store_true", help="Include every eligible recording")
    limits.add_argument("--counts", nargs=3, type=int, metavar=("TRAIN", "VAL", "TEST"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if args.categories:
        cfg["categories"] = args.categories
    if args.all:
        cfg["counts"] = dict.fromkeys(("train", "validation", "test"))
    if args.counts:
        cfg["counts"] = dict(zip(("train", "validation", "test"), args.counts))
    rows = select_categories(cfg)
    stats = defaultdict(float)
    for r in rows:
        stats[r["split"] + "/" + r["category"]] += float(r["duration_seconds"])
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out / "selected.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "settings.json").write_text(json.dumps(dict(cfg, seconds=stats), indent=2))
    print(len(rows), "recordings", dict(stats))


if __name__ == "__main__":
    main()
