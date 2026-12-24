"""Per-clip records, category averages and randomized listening forms."""

import csv
import json
from pathlib import Path
import random

import numpy as np
import soundfile as sf

from .pairs import evaluate_pair


def write_table(path, rows):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(logger, pairs, step, seed=1234, mel=None, split="validation"):
    """Yield (id, category, reference, reconstruction, sr, monophonic) from the caller."""
    if split not in ("validation", "test"):
        raise ValueError(split)
    root = logger.root / "evaluation" / f"{split}_{step}"
    root.mkdir(exist_ok=False)
    listening = root / "listening"
    listening.mkdir()
    rows, key, form, seen = [], [], [], set()
    rng = random.Random(seed)
    for i, (uid, category, x, y, sr, mono) in enumerate(pairs):
        # Training callers may supply detached or live GPU tensors.
        x, y = [
            (
                a.detach().cpu().double().numpy()
                if hasattr(a, "detach")
                else np.asarray(a, dtype=float)
            )
            for a in (x, y)
        ]
        scores = evaluate_pair(x, y, sr, category, monophonic=mono, mel=mel)
        rows.append(dict(id=uid, category=category, sample_rate=sr, **scores))
        if category not in seen and split == "validation":
            logger.preview(step, category, x, y, sr, mel)
        seen.add(category)
        # Randomize reference placement. Human listeners score overall audio quality 1–5.
        order = ["reference", "reconstruction"]
        rng.shuffle(order)
        for label, role in zip("AB", order):
            filename = f"{i:04}_{label}.wav"
            audio = np.asarray(x if role == "reference" else y)
            sf.write(listening / filename, audio, sr, subtype="FLOAT")
            key.append(dict(file=filename, id=uid, role=role, category=category))
            form.append(dict(file=filename, quality_1_to_5=""))
    if not rows:
        raise ValueError("No audio pairs")
    write_table(root / "metrics.csv", rows)
    write_table(root / "listening_key.csv", key)
    write_table(listening / "ratings.csv", form)
    (listening / "instructions.txt").write_text(
        "Rate each clip independently for overall quality. Use 1 bad, 2 poor, 3 fair, "
        "4 good, 5 excellent. Keep playback volume fixed. Enter one score per file in ratings.csv."
    )
    summary = {}
    for category in sorted(seen):
        group = [r for r in rows if r["category"] == category]
        means, counts = {}, {}
        for name in set().union(*group) - {"id", "category", "sample_rate"}:
            values = [r[name] for r in group if r.get(name) is not None]
            counts[name] = len(values)
            means[name] = float(np.mean(values)) if values else None
        logger.scalars(f"{split}/{category}", means, step)
        summary[category] = dict(mean=means, valid_count=counts)
    (root / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    logger.flush()
    return summary


def listening_results(directory, forms):
    """Average submitted human scores by condition without inventing missing ratings."""
    root = Path(directory)
    with (root / "listening_key.csv").open() as stream:
        key = {r["file"]: r for r in csv.DictReader(stream)}
    groups = {}
    for form in forms:
        seen = set()
        with Path(form).open() as stream:
            for row in csv.DictReader(stream):
                name = row["file"]
                score = int(row["quality_1_to_5"])
                if score not in range(1, 6) or name in seen:
                    raise ValueError("Invalid or duplicate rating")
                seen.add(name)
                entry = key[name]
                groups.setdefault(entry["role"], []).append(score)
        if seen != set(key):
            raise ValueError("Incomplete form")
    result = {k: dict(mean=float(np.mean(v)), ratings=len(v)) for k, v in groups.items()}
    (root / "listening_results.json").write_text(json.dumps(result, indent=2))
    return result
