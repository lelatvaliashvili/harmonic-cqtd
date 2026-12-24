"""Select a configuration, build the components and launch training or evaluation."""

import argparse
import shutil
from pathlib import Path
import random

import numpy as np
import torch

from harmonic_cqtd.data.experiment import ExperimentData
from harmonic_cqtd.evaluation.evaluator import evaluate_checkpoint
from harmonic_cqtd.representations.mel import MelSpectrogram
from harmonic_cqtd.training.checkpoint import CheckpointManager
from harmonic_cqtd.training.factory import build_models, load_experiment
from harmonic_cqtd.training.logger import create_run
from harmonic_cqtd.training.trainer import GANTrainer, load_profile, resolve_device


def train(args, data, cfg):
    exp = load_experiment(args.variant, seed=args.seed)
    if exp["sampling_rate"] != data.cfg["sampling_rate"]:
        raise ValueError("Dataset and model sample rates differ")
    ds = data.dataset("train", cfg["segment_samples"])
    val = data.dataset("validation")
    # HiFi-GAN drops the last incomplete batch. Here an epoch is a draw budget.
    if cfg["steps_per_epoch"] is None:
        cfg["steps_per_epoch"] = max(1, len(ds) // cfg["batch_size"])
    print("Device", cfg["device"], "steps per scheduling epoch", cfg["steps_per_epoch"])
    end = cfg["max_steps"] if args.until is None else args.until
    if not 0 < end <= cfg["max_steps"]:
        raise ValueError("Choose a positive end step within the profile budget")

    settings = dict(experiment=exp, profile=cfg, dataset_id=data.id)
    random.seed(exp["seed"])
    np.random.seed(exp["seed"] % 2**32)
    torch.manual_seed(exp["seed"])
    generator, branches = build_models(exp, cfg["device"])
    trainer = GANTrainer(
        generator, branches, MelSpectrogram(generator.h, generator.h.fmax_for_loss), cfg
    )
    if not args.resume:
        create_run(args.run, settings, args.manifests / "train.csv")
        for name in ("experiment.json", "validation.csv", "test.csv", "generalization.csv"):
            shutil.copyfile(args.manifests / name, args.run / name)
    elif not (args.run / "checkpoints").is_dir():
        raise FileNotFoundError("No checkpoint directory to resume")

    checkpoints = CheckpointManager(args.run / "checkpoints", settings)
    trainer.fit(ds, val, checkpoints, args.run, resume=args.resume, until=args.until)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", required=True, type=Path, help="Directory containing the three audio datasets"
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        default=Path("data/manifests/experiment"),
        help="Directory with experiment.json and the split CSVs",
    )
    parser.add_argument(
        "--expected",
        required=True,
        help="SHA-256 of experiment.json printed by prepare_experiment.py prepare",
    )
    parser.add_argument(
        "--run",
        required=True,
        type=Path,
        help="Output directory for a new run, or an existing directory for resume or evaluation",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    training = commands.add_parser("train")
    training.add_argument("variant", choices=list("ABCDE"))
    training.add_argument(
        "--profile",
        default="cpu_smoke",
        help="Training settings from configs/training/hifigan_v2.yaml (cpu_smoke, cpu_overfit or gpu_train)",
    )
    training.add_argument("--seed", type=int)
    training.add_argument("--device", choices=["cpu", "cuda", "auto"])
    training.add_argument(
        "--resume",
        action="store_true",
        help="Restore latest.pt from the run, with previous.pt as backup",
    )
    training.add_argument("--until", type=int)
    scoring = commands.add_parser("evaluate")
    scoring.add_argument("--split", choices=["test", "generalization"], default="test")
    scoring.add_argument(
        "--checkpoint", choices=["best.pt", "latest.pt", "final.pt"], default="best.pt"
    )
    scoring.add_argument("--device", default="cpu")
    scoring.add_argument("--examples", type=int, default=1, help="Listening pairs per category")
    args = parser.parse_args()
    if args.action == "train":
        cfg = load_profile(args.profile)
        cfg["device"] = resolve_device(args.device or cfg["device"])
    else:
        args.device = resolve_device(args.device)
    data = ExperimentData(args.root, args.manifests, args.expected)
    if args.action == "train":
        train(args, data, cfg)
    else:
        report = evaluate_checkpoint(
            data,
            args.run,
            split=args.split,
            checkpoint=args.checkpoint,
            device=args.device,
            examples=args.examples,
        )
        print("Evaluation report", report)


if __name__ == "__main__":
    main()
