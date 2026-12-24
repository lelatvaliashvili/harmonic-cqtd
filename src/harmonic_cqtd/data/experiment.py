"""Prepare the experiment datasets, split recordings, and check for data leakage."""

import csv
import hashlib
from math import ceil
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from .manifest import SPLITS, rank
from .dataset import MixedAudio, is_active


def calculate_file_fingerprints(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def discover(root, cfg):
    """Find recordings and assign partitions."""
    seed = cfg["seed"]
    songs = sorted((root / "M4Singer").rglob("*#*/*.wav"))
    singers = {p.parent.name.split("#", 1)[0] for p in songs}
    ordered = sorted(singers, key=lambda x: rank(x, seed))

    v, t = cfg["validation_singers"], cfg["test_singers"]
    if min(v, t) < 1 or len(ordered) <= v + t:
        raise ValueError("Need more M4Singer/<singer>#<song>/*.wav singer groups")

    for p in songs:
        singer, song = p.parent.name.split("#", 1)
        if singer in ordered[:v]:
            split = "validation"
        elif singer in ordered[v : v + t]:
            split = "test"
        else:
            split = "train"
        yield p, "m4singer", "singing", singer, song, split

    partitions = {
        "train-clean-100": "train",
        "dev-clean": "validation",
        "test-clean": "test",
    }
    for partition, split in partitions.items():
        for path in sorted((root / "LibriTTS" / partition).glob("*/*/*.wav")):
            speaker = path.parents[1].name
            yield path, "libritts", "speech", speaker, "", split

    instrument_stems = cfg["instrument_stems"]
    all_stems = instrument_stems + cfg["generalization_stems"]
    allowed_stems = {"bass", "other", "vocals", "drums", "mixture"}
    if not instrument_stems or len(set(all_stems)) != len(all_stems):
        raise ValueError("Invalid or overlapping MUSDB stems")
    if not set(all_stems).issubset(allowed_stems):
        raise ValueError("Invalid or overlapping MUSDB stems")

    for partition in ("train", "test"):
        tracks = []
        for folder in (root / "musdb18hq" / partition).glob("*"):
            if folder.is_dir() and not folder.name.startswith("."):
                tracks.append(folder)
        tracks.sort(key=lambda folder: rank(folder.name, seed))

        # Assign the whole track before selecting any of its stems.
        for index, folder in enumerate(tracks):
            if partition == "test":
                split = "test"
                stems = all_stems
            elif index < cfg["validation_tracks"]:
                split = "validation"
                stems = instrument_stems
            else:
                split = "train"
                stems = instrument_stems

            for stem in stems:
                if stem in instrument_stems:
                    category = "instruments"
                else:
                    category = stem
                path = folder / (stem + ".wav")
                yield path, "musdb18hq", category, "", folder.name, split


def audit(rows):
    """Check recording uniqueness and prevent leakage across partitions."""
    identity_splits = {}
    audio_splits = {}
    paths = set()
    ids = set()

    for row in rows:
        path = Path(row["path"])
        if path.is_absolute() or ".." in path.parts or path in paths or row["id"] in ids:
            raise ValueError(f"Duplicate or invalid recording {path}")
        paths.add(path)
        ids.add(row["id"])

        split = row["split"]
        identity = row["speaker_id"] or row["track_id"]
        key = (row["dataset"], identity)
        if not identity:
            raise ValueError(f"Identity leakage {key}")
        if key not in identity_splits:
            identity_splits[key] = split
        elif identity_splits[key] != split:
            raise ValueError(f"Identity leakage {key}")

        fingerprint = row["pcm_sha256"]
        if fingerprint not in audio_splits:
            audio_splits[fingerprint] = split
        elif audio_splits[fingerprint] != split:
            raise ValueError(f"Duplicate audio across splits {path}")


def _crop_frames(split, source_rate, cfg):
    """Convert the requested crop length to frames at the original WAV rate."""
    if split == "train":
        samples = cfg["training_samples"]
    else:
        samples = cfg["evaluation_samples"]
    return ceil(samples * source_rate / cfg["sampling_rate"])


def _inspect_audio(path, count, min_rms_dbfs):
    """Measure peak and fingerprint once per file, skipping inactive recordings."""
    pcm_hash = hashlib.sha256()
    active = False
    peak = 0.0
    with sf.SoundFile(path) as audio:
        for block in audio.blocks(blocksize=count, dtype="float32", always_2d=True):
            pcm_hash.update(block.astype("<f4", copy=False).tobytes())
            mono = block.mean(axis=1)
            peak = max(peak, float(np.abs(mono).max()))

            # Check the final full crop without hashing overlapping samples twice.
            if len(mono) < count:
                audio.seek(len(audio) - count)
                mono = audio.read(count, dtype="float32", always_2d=True).mean(axis=1)
            if is_active(mono, min_rms_dbfs):
                active = True

    if not active:
        return None
    return dict(
        sha256=calculate_file_fingerprints(path),
        pcm_sha256=pcm_hash.hexdigest(),
        recording_peak=peak,
    )


def prepare(root, out, config):
    cfg = yaml.safe_load(config.read_text())

    if cfg["sampling_rate"] != 22050:
        raise ValueError("This HiFi-GAN V2 experiment uses 22050 Hz")
    if not 2048 <= cfg["training_samples"] <= cfg["evaluation_samples"]:
        raise ValueError("Expected 2048 <= training_samples <= evaluation_samples")
    if not -120 <= cfg["min_rms_dbfs"] <= 0:
        raise ValueError("Expected an RMS threshold between -120 and 0 dBFS")
    pools = defaultdict(list)
    for p, dataset, category, speaker, track, split in discover(root, cfg):
        info = sf.info(p)
        if info.frames < _crop_frames(split, info.samplerate, cfg):
            continue

        rel_path = p.relative_to(root).as_posix()
        pools[split, category].append(
            dict(
                id=rank(rel_path, 0)[:20],
                path=rel_path,
                dataset=dataset,
                domain=category,
                category=category,
                speaker_id=speaker,
                track_id=track,
                split=split,
                sample_rate=info.samplerate,
                channels=info.channels,
                duration_seconds=info.duration,
            )
        )
    rows, stats = [], {}
    for split_index, split in enumerate(SPLITS):
        categories = ["singing", "speech", "instruments"]
        if split == "test":
            categories += cfg["generalization_stems"]

        for category in categories:
            if category in cfg["generalization_stems"]:
                cap = None
            else:
                cap = cfg["hours"][category][split_index]

            seconds = 0
            selected = []
            identities = set()
            candidates = pools[split, category]
            candidates.sort(key=lambda row: rank(row["id"], cfg["seed"]))
            for row in candidates:
                if cap is not None and seconds >= cap * 3600:
                    break
                count = _crop_frames(split, row["sample_rate"], cfg)
                details = _inspect_audio(root / row["path"], count, cfg["min_rms_dbfs"])
                if details is None:
                    continue

                row.update(details)
                selected.append(row)
                identities.add(row["speaker_id"] or row["track_id"])
                seconds += row["duration_seconds"]

            if not selected:
                raise ValueError(f"No usable files for {split}/{category}")
            stats[f"{split}/{category}"] = dict(
                files=len(selected),
                hours=seconds / 3600,
                target_hours=cap,
                shortfall=cap is not None and seconds < cap * 3600,
                identities=len(identities),
            )
            rows.extend(selected)

    audit(rows)
    out.mkdir(parents=True, exist_ok=False)
    manifests = defaultdict(list)
    with (out / "files.list").open("wb") as file_list:
        for row in rows:
            file_list.write(row["path"].encode("utf-8") + b"\0")
            # Extra MUSDB stems share the test partition but have a separate report.
            if row["category"] in cfg["generalization_stems"]:
                manifests["generalization"].append(row)
            else:
                manifests[row["split"]].append(row)

    hashes = {}
    for name in (*SPLITS, "generalization"):
        path = out / (name + ".csv")
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(manifests[name])
        hashes[name] = calculate_file_fingerprints(path)
    report = dict(config=cfg, statistics=stats, manifests=hashes)
    (out / "experiment.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    return report


def _manifest_split(name):
    if name == "generalization":
        return "test"
    return name


class ExperimentData:
    def __init__(self, root, directory, expected=None):
        self.root = Path(root)
        path = Path(directory) / "experiment.json"
        self.id = calculate_file_fingerprints(path)
        if expected and self.id != expected:
            raise ValueError("Dataset fingerprint mismatch")

        report = json.loads(path.read_text())
        self.cfg = report["config"]
        self.rows = {}
        for name in (*SPLITS, "generalization"):
            csv_path = path.parent / (name + ".csv")
            if calculate_file_fingerprints(csv_path) != report["manifests"][name]:
                raise ValueError(f"Modified manifest {name}")

            with csv_path.open(encoding="utf-8", newline="") as f:
                self.rows[name] = list(csv.DictReader(f))
            split = _manifest_split(name)

            if any(r["split"] != split for r in self.rows[name]):
                raise ValueError(f"Unexpected split in {name}")

        audit(r for rows in self.rows.values() for r in rows)
        for rows in self.rows.values():
            for r in rows:
                if calculate_file_fingerprints(self.root / r["path"]) != r["sha256"]:
                    raise ValueError(f"Changed audio {r['path']}")

    def dataset(self, name, samples=None):
        split = _manifest_split(name)
        if split == "train" and "training_samples" in self.cfg:
            if samples is not None and samples != self.cfg["training_samples"]:
                raise ValueError("Training segment length differs from frozen experiment")
            samples = self.cfg["training_samples"]
        return MixedAudio(
            self.rows[name],
            self.root,
            split,
            samples or self.cfg["evaluation_samples"],
            self.cfg["seed"],
            self.cfg["sampling_rate"],
            min_rms_dbfs=self.cfg.get("min_rms_dbfs"),
        )
