"""Label existing speech and MUSDB mixtures plus optional sibling stems."""

from pathlib import Path
import soundfile as sf

from .manifest import scan, validate, rank, SPLITS


def catalog(root, minimum):
    for row in scan(root, minimum):
        if row["domain"] == "speech":
            yield dict(row, category="speech", source_kind="utterance")
            continue
        yield dict(row, category="polyphonic", source_kind="mixture")
        for stem, category in (("vocals", "singing"), ("other", "instrumental")):
            path = Path(row["path"]).with_name(stem + ".wav")
            if (Path(root) / path).is_file():
                info = sf.info(Path(root) / path)
                if info.duration >= minimum:
                    yield dict(
                        row,
                        id=row["id"] + "_" + stem,
                        path=str(path),
                        sample_rate=info.samplerate,
                        channels=info.channels,
                        duration_seconds=info.duration,
                        category=category,
                        source_kind=stem,
                    )


def select_categories(config):
    rows = list(catalog(config["root"], config["min_seconds"]))
    validate(rows)
    selected = []
    for split in SPLITS:
        for category in config["categories"]:
            pool = [r for r in rows if r["split"] == split and r["category"] == category]
            n = config["counts"][split]
            if not pool or (n is not None and (n < 1 or n > len(pool))):
                raise ValueError(f"{split}/{category}: available {len(pool)}, requested {n}")
            selected.extend(sorted(pool, key=lambda r: rank(r["id"], config["seed"]))[:n])
    if not selected:
        raise ValueError("Select at least one category")
    validate(selected)
    return selected
