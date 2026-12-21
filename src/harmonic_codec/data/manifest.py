import csv
import hashlib
from pathlib import Path

import soundfile as sf

FIELDS = ("id", "path", "dataset", "domain", "speaker_id", "track_id", "group_id",
          "sample_rate", "channels", "duration_seconds", "split", "license")
SPLITS = ("train", "validation", "test")
DOMAINS = ("speech", "music")


def rank(key, seed):
    return hashlib.sha256(f"{seed}/{key}".encode()).hexdigest()


def validate(rows):
    groups, ids, paths = {}, set(), set()
    for r in rows:
        if not r["id"] or Path(r["id"]).name != r["id"]:
            raise ValueError("Invalid recording ID")
        path = Path(r["path"])
        if path.is_absolute() or ".." in path.parts or path in paths or r["id"] in ids:
            raise ValueError(f"Duplicate or invalid record: {r['path']}")
        ids.add(r["id"])
        paths.add(path)
        if r["domain"] not in DOMAINS or r["split"] not in SPLITS or not r["group_id"]:
            raise ValueError(f"Invalid labels: {r}")
        if groups.setdefault(r["group_id"], r["split"]) != r["split"]:
            raise ValueError(f"Group leakage: {r['group_id']}")


def scan(root, min_seconds=3):
    root = Path(root)
    rows = []

    def add(path, dataset, domain, speaker, track, split, license_name):
        info = sf.info(path)
        if info.duration < min_seconds:
            return
        rel = path.relative_to(root).as_posix()
        rows.append(dict(id=dataset+"_"+rank(rel, 0)[:16], path=rel, dataset=dataset,
                         domain=domain, speaker_id=speaker, track_id=track,
                         group_id=dataset+"/"+(speaker or track), sample_rate=info.samplerate,
                         channels=info.channels, duration_seconds=f"{info.duration:.8f}",
                         split=split, license=license_name))

    for partition, split in zip(("train-clean-100", "dev-clean", "test-clean"), SPLITS):
        for path in sorted((root/"LibriTTS"/partition).glob("*/*/*.wav")):
            add(path, "libritts", "speech", path.parents[1].name, "", split, "CC BY 4.0")
    for partition in ("train", "test"):
        for path in sorted((root/"musdb18hq"/partition).glob("*/mixture.wav")):
            track = path.parent.name
            # Fixed track hash keeps membership stable as a partial installation grows.
            split = "test" if partition == "test" else (
                "validation" if int(rank(track, 1234), 16) % 100 < 15 else "train")
            add(path, "musdb18hq", "music", "", track, split,
                "MUSDB18-HQ educational terms (Zenodo 3338373)")
    validate(rows)
    return rows


def select(rows, counts, seed):
    validate(rows)
    chosen = []
    for split in SPLITS:
        n = counts[split]
        for domain in DOMAINS:
            pool = [r for r in rows if r["split"] == split and r["domain"] == domain]
            if not pool or (n is not None and (n < 1 or len(pool) < n)):
                raise ValueError(f"{split}/{domain}: found {len(pool)}, need {n or 'at least one'}")
            chosen.extend(sorted(pool, key=lambda r: rank(r["id"], seed))[:n])
    return chosen


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    validate(rows)
    return rows

def upstream_lists(directory, rows):
    """NVIDIA appends .wav and strips everything after a pipe."""
    for split in SPLITS:
        stems = [r["path"][:-4] for r in rows if r["split"] == split]
        if any("|" in s or "\n" in s for s in stems):
            raise ValueError("Unsupported BigVGAN path delimiter")
        (directory/f"{split}.txt").write_text("".join(s+"\n" for s in stems))
