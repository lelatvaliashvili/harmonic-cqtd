"""Checkpoint evaluation and export of per-clip scores and listening examples."""

from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

import soundfile as sf
import torch

from .pairs import evaluate_pair
from ..vocoders.inference import load_generator


@torch.no_grad()
def evaluate_checkpoint(
    data, run_dir, *, checkpoint="best.pt", split="test", device="cpu", examples=1
):
    """Score one saved generator on the fixed crops from a held-out split."""
    checkpoint_path = run_dir / "checkpoints" / checkpoint
    generator, settings, step = load_generator(checkpoint_path, device, data.id)
    dataset = data.dataset(split)
    out = run_dir / "evaluation" / f"{split}-{checkpoint}-{step}"
    listening = run_dir / "evaluation" / "listening" / out.name
    if examples < 0:
        raise ValueError("Choose a nonnegative number of examples")
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = defaultdict(int)
    scores = defaultdict(lambda: defaultdict(list))
    with Path(str(out) + ".jsonl").open("w") as f:
        for item in dataset:
            cat = item["category"]
            x = item["audio"]
            y = generator(x.unsqueeze(0).to(device))[0, 0]
            if saved[cat] < examples:
                listening.mkdir(parents=True, exist_ok=True)
                for label, signal in (("reference", x[0]), ("reconstructed", y)):
                    path = listening / f"{cat}-{item['id']}-{label}.wav"
                    sf.write(path, signal.cpu().numpy(), dataset.sampling_rate, subtype="FLOAT")
                saved[cat] += 1
            values = evaluate_pair(
                x[0], y, dataset.sampling_rate, cat, monophonic=cat in ("singing", "speech")
            )
            print(
                json.dumps(
                    dict(id=item["id"], start=item["start_native"], category=cat, metrics=values),
                    allow_nan=False,
                ),
                file=f,
            )
            for key, value in values.items():
                if value is not None:
                    scores[cat][key].append(value)
    summary = {
        cat: {k: dict(mean=mean(v), count=len(v)) for k, v in metrics.items()}
        for cat, metrics in scores.items()
    }
    report = dict(
        settings=settings,
        step=step,
        split=split,
        checkpoint=checkpoint,
        samples=dataset.samples,
        summary=summary,
    )
    Path(str(out) + ".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return Path(str(out) + ".json")
