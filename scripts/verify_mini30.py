"""Validate the mini30 WAVs before preparing manifests, without running a model."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from harmonic_codec.data.manifest import scan, select, read_csv, SPLITS


def check(cfg):
    root = Path(cfg["root"])
    counts = cfg["profiles"]["mini30"]
    rows = select(scan(root, cfg["min_seconds"]), counts, cfg["seed"])
    reports, seen = [], set()
    for r in rows:
        path = root / r["path"]
        meta = json.loads(path.with_suffix(".source.json").read_text())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"] or digest in seen or meta["path"] != r["path"]:
            raise ValueError(f"Duplicate or changed WAV: {path}")
        seen.add(digest)
        x, sr = sf.read(path, always_2d=True)
        if (sr, x.shape[1]) != ((24000, 1) if r["domain"] == "speech" else (44100, 2)):
            raise ValueError(f"Unexpected audio format: {path}")
        duration = len(x) / sr
        if not 5 <= duration <= 10 or abs(meta["end_seconds"]-meta["start_seconds"]-duration) > 1/sr:
            raise ValueError(f"Invalid excerpt length: {path}")
        mono = x.mean(axis=1)
        mid = len(mono)//2
        core = mono[mid-3*sr//2:mid+3*sr//2]
        rms = np.mean(core**2)
        if not np.isfinite(x).all() or rms < 1e-5:
            raise ValueError(f"Silent or invalid center: {path}")
        reports.append(dict(id=r["id"], domain=r["domain"], split=r["split"],
                            center_dbfs=round(10*np.log10(rms), 2), **meta))
    with Path("configs/data/mini30_sources.csv").open(encoding="utf-8", newline="") as f:
        expected = {r["id"]: r["sha256"] for r in csv.DictReader(f)}
    if expected != {r["id"]: r["sha256"] for r in reports}:
        raise ValueError("Selected audio differs from the published mini30 selection")
    print("Counts:", Counter((r["split"], r["domain"]) for r in rows))
    for split in SPLITS:
        subset = [r for r in rows if r["split"] == split]
        print(split, "speakers:", sorted({r["speaker_id"] for r in subset if r["speaker_id"]}),
              "tracks:", len({r["track_id"] for r in subset if r["track_id"]}))
    print("Seconds:", sum(float(r["duration_seconds"]) for r in rows))
    directory = Path(cfg["manifest_dir"])/"mini30"
    if directory.exists():
        rows = [{key: str(value) for key, value in row.items()} for row in rows]
        if read_csv(directory/"selected.csv") != rows:
            raise ValueError("Selected CSV differs from on-disk subset")
        for split in SPLITS:
            subset = [r for r in rows if r["split"] == split]
            if read_csv(directory/f"{split}.csv") != subset:
                raise ValueError(f"{split} CSV mismatch")
            stems = (directory/f"{split}.txt").read_text().splitlines()
            if [s+".wav" for s in stems] != [r["path"] for r in subset]:
                raise ValueError(f"{split} file list mismatch")
        with (directory/"provenance.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=reports[0])
            writer.writeheader()
            writer.writerows(reports)
        print("Verified CSV and TXT files and wrote provenance.csv")


if __name__ == "__main__":
    check(yaml.safe_load(Path("configs/data/mixed_24k.yaml").read_text()))
