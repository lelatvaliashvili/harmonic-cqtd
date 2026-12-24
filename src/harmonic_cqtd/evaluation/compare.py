"""Compare a single seed across variants using the same held-out crops."""

import json
from statistics import mean


def read_scores(path):
    report = json.loads(path.read_text())
    settings = report["settings"]
    experiment = settings["experiment"]
    controls = {
        "dataset_id": settings["dataset_id"] if "dataset_id" in settings else settings["study"],
        "profile": settings["profile"],
        "seed": experiment["seed"],
        "generator": experiment["generator"],
        "rate": experiment["sampling_rate"],
        "waveform": experiment["waveform_branches"],
        "architecture": experiment["spectral"]["architecture"],
        "split": report["split"],
        "samples": report["samples"],
        "checkpoint": report["checkpoint"],
    }
    # Validation-selected checkpoints may legitimately occur at different steps.
    if report["checkpoint"] in ("latest.pt", "final.pt"):
        controls["step"] = report["step"]
    clips = {}
    with path.with_suffix(".jsonl").open() as stream:
        for line in stream:
            clip = json.loads(line)
            key = (clip["category"], clip["id"], clip["start"])
            if key in clips:
                raise ValueError(f"Duplicate clip in {path}")
            clips[key] = clip["metrics"]
    if not clips:
        raise ValueError(f"Empty evaluation in {path}")
    return experiment["variant"], report["step"], controls, clips


def compare(paths):
    """Report each mean on the same valid observations across all variants."""
    variants = {}
    controls = None
    for path in paths:
        variant, step, current, clips = read_scores(path)
        if variant in variants:
            raise ValueError(f"Repeated variant {variant}")
        if controls is None:
            controls = current
            keys = sorted(clips)
        elif controls != current or sorted(clips) != keys:
            raise ValueError(f"Unmatched experiment settings or evaluation crops in {path}")
        variants[variant] = (step, clips)
    if len(variants) < 2:
        raise ValueError("Provide at least two variants")
    for category in sorted({key[0] for key in keys}):
        group = [key for key in keys if key[0] == category]
        metrics = sorted({m for _, clips in variants.values() for k in group for m in clips[k]})
        for metric in metrics:
            valid = [
                k
                for k in group
                if all(clips[k].get(metric) is not None for _, clips in variants.values())
            ]
            if not valid:
                continue
            for variant, (step, clips) in sorted(variants.items()):
                yield dict(
                    dataset_id=controls["dataset_id"],
                    split=controls["split"],
                    seed=controls["seed"],
                    variant=variant,
                    step=step,
                    category=category,
                    metric=metric,
                    mean=mean(clips[k][metric] for k in valid),
                    paired=len(valid),
                    total=len(group),
                )
