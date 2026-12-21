"""Index local data without copying or downloading it."""
import argparse
from collections import Counter
import json
from pathlib import Path

import yaml
from harmonic_codec.data.manifest import scan, select, write_csv, SPLITS, upstream_lists


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/data/mixed_24k.yaml"))
    parser.add_argument("--profile", default="smoke")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    rows = scan(cfg["root"], cfg["min_seconds"])
    print("Eligible recordings:", Counter((r["split"], r["domain"]) for r in rows))
    if args.inspect_only:
        return
    chosen = select(rows, cfg["profiles"][args.profile], cfg["seed"])
    out = Path(cfg["manifest_dir"]) / args.profile
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out/"master.csv", rows)
    write_csv(out/"selected.csv", chosen)
    for split in SPLITS:
        write_csv(out/f"{split}.csv", [r for r in chosen if r["split"] == split])
    upstream_lists(out, chosen)
    (out/"settings.json").write_text(json.dumps(cfg, indent=2))
    print(out, Counter((r["split"], r["domain"]) for r in chosen))


if __name__ == "__main__":
    main()
