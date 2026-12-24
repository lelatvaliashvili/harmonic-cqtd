"""Run disposable optimizer steps on training crops. No checkpoints are written."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from harmonic_cqtd.data.dataset import MixedAudio, train_loader
from harmonic_cqtd.data.manifest import read_csv
from harmonic_cqtd.representations.mel import MelSpectrogram
from harmonic_cqtd.training.factory import build_models, load_experiment
from harmonic_cqtd.training.logger import measure_step
from harmonic_cqtd.training.trainer import GANTrainer, load_profile, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=list("ABCDE"))
    parser.add_argument("--profile", default="cpu_smoke")
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests/smoke_test"))
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    cfg = load_profile(args.profile)
    cfg["device"] = resolve_device(cfg["device"])
    exp = load_experiment(args.variant)
    count = args.steps + args.warmup
    if args.warmup < 0 or args.steps < 1 or count > cfg["max_steps"]:
        parser.error("Use positive measured steps within the profile budget including warmup")
    if cfg["device"] == "cpu":
        torch.set_num_threads(2)
    settings = json.loads((args.manifest_dir / "settings.json").read_text())
    if settings["sampling_rate"] != exp["sampling_rate"]:
        parser.error("Manifest sampling rate differs from experiment")
    ds = MixedAudio(
        read_csv(args.manifest_dir / "selected.csv"),
        settings["root"],
        "train",
        cfg["segment_samples"],
        settings["seed"],
        exp["sampling_rate"],
    )
    if cfg["steps_per_epoch"] is None:
        cfg["steps_per_epoch"] = max(1, len(ds) // cfg["batch_size"])
    batches = iter(train_loader(ds, cfg["batch_size"], 0, count))
    generator, branches = build_models(exp, cfg["device"])
    trainer = GANTrainer(
        generator, branches, MelSpectrogram(generator.h, generator.h.fmax_for_loss), cfg
    )
    modules = {"generator": generator, **branches}
    # Track one trainable tensor per module without copying the entire model.
    tracked = {
        name: next(p for p in module.parameters() if p.requires_grad)
        for name, module in modules.items()
    }
    before = {name: p.detach().clone() for name, p in tracked.items()}
    durations = []
    for i in range(count):
        if i == 0 or not cfg["fixed_training_crop"]:
            batch = next(batches)
        with measure_step(trainer.device, cfg["batch_size"]) as perf:
            metrics = trainer.train_step(batch)
        if i == 0:
            changes = {
                name: (p.detach() - before[name]).abs().max().item() for name, p in tracked.items()
            }
            if not all(v > 0 for v in changes.values()):
                raise RuntimeError(f"Expected parameter updates: {changes}")
            print("First step, max parameter changes", changes)
        if i >= args.warmup:
            durations.append(perf["step_seconds"])
            print(
                "Step",
                trainer.global_step,
                {k: round(v.item(), 5) for k, v in metrics.items()},
                perf,
            )
    print("Median seconds per update", median(durations))


if __name__ == "__main__":
    main()
