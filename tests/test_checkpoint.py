"""Small CPU runs exercise recovery without external recordings or a GPU."""

import json
import random
import signal

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch import nn

from harmonic_cqtd.data.dataset import train_loader
from harmonic_cqtd.discriminators.adapters import PairedDiscriminatorAdapter
from harmonic_cqtd.training.checkpoint import CheckpointManager, stop_requests
from harmonic_cqtd.training.logger import RunLogger
from harmonic_cqtd.training.trainer import GANTrainer, load_profile, resolve_device


class Branch(nn.Conv1d):
    def forward(self, audio):
        score = super().forward(audio)
        return [score], [[score]]


class Draws:
    seed = 12

    def __getitem__(self, index):
        # Exercise all three RNGs after restoring a checkpoint.
        return {"audio": torch.randn(1, 16) + random.random() + np.random.rand() + index}


def build(directory):
    cfg = load_profile()
    cfg.update(
        steps_per_epoch=2, lr_decay=0.9, milestone_interval=2, keep_milestones=2, max_steps=6
    )
    generator = nn.Sequential(nn.Dropout(0.1), nn.Conv1d(1, 1, 1))
    branches = nn.ModuleDict({"test": PairedDiscriminatorAdapter(Branch(1, 1, 1))})
    trainer = GANTrainer(generator, branches, nn.Identity(), cfg)
    manager = CheckpointManager(directory, dict(profile=cfg, dataset_id="one"))
    return trainer, manager


def test_resume_rng_schedule_and_retention(tmp_path):
    trainer, manager = build(tmp_path)
    for batch in train_loader(Draws(), 1, 0, 6):
        trainer.train_step(batch)
        if trainer.global_step == 2:
            manager.save(trainer, 0.4)
    resumed, restored = build(tmp_path)
    restored.resume(resumed)
    for batch in train_loader(Draws(), 1, resumed.global_step, 6):
        resumed.train_step(batch)
        if restored.due(resumed.global_step):
            restored.save(resumed, 0.7)
    for key in manager.components:
        torch.testing.assert_close(
            getattr(trainer, key).state_dict(), getattr(resumed, key).state_dict(), rtol=0, atol=0
        )
    assert resumed.optimizer_g.param_groups[0]["lr"] == pytest.approx(0.0002 * 0.9**3)
    assert restored.best_step == 2 and restored.best == 0.4
    for name, step in (("generator", 2), ("best", 2), ("previous", 4), ("latest", 6), ("final", 6)):
        assert torch.load(tmp_path / f"{name}.pt", weights_only=True)["step"] == step
    assert sorted(p.name for p in (tmp_path / "milestones").glob("*.pt")) == [
        "step_000000004.pt",
        "step_000000006.pt",
    ]


def test_corrupt_latest_preserves_previous(tmp_path):
    trainer, manager = build(tmp_path)
    for batch in train_loader(Draws(), 1, 0, 2):
        trainer.train_step(batch)
        manager.save(trainer)
    manager.latest.write_bytes(b"truncated")
    resumed, restored = build(tmp_path)
    with pytest.warns(RuntimeWarning, match="previous"):
        restored.resume(resumed)
    assert resumed.global_step == 1
    resumed.train_step(next(iter(train_loader(Draws(), 1, 1, 2))))
    restored.save(resumed, pending_validation=True)
    assert torch.load(restored.previous, weights_only=True)["step"] == 1
    fresh, recovery = build(tmp_path)
    recovery.resume(fresh)
    assert recovery.pending_validation and fresh.global_step == 2
    recovery.settings["dataset_id"] = "other"
    with pytest.raises(ValueError, match="settings"):
        recovery.resume(fresh)


def test_log_replay(tmp_path):
    with RunLogger(tmp_path) as logger:
        logger.scalars("validation", {"loss": 1}, 1)
        logger.scalars("validation", {"loss": 2}, 2)
    with RunLogger(tmp_path, resume_step=1) as logger:
        logger.scalars("validation", {"loss": 3}, 2)
    rows = (tmp_path / "metrics.jsonl").read_text().splitlines()
    assert [json.loads(row)["values"]["loss"] for row in rows] == [1, 3]
    events = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    assert [s.value for s in events.Scalars("validation/loss")] == [1, 3]


def test_signal_and_device(monkeypatch):
    old = signal.getsignal(signal.SIGTERM)
    with stop_requests() as stop:
        signal.raise_signal(signal.SIGTERM)
        assert stop == ["SIGTERM"]
    assert signal.getsignal(signal.SIGTERM) == old
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("auto") == "cpu"
    with pytest.raises(RuntimeError, match="CUDA requested"):
        resolve_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda"


def test_recover_interrupted_publication(tmp_path, monkeypatch):
    trainer, manager = build(tmp_path)
    trainer.train_step(next(iter(train_loader(Draws(), 1, 0, 1))))

    def interrupted(state):
        raise OSError("interrupted during copy")

    monkeypatch.setattr(manager, "_publish", interrupted)
    with pytest.raises(OSError):
        manager.save(trainer, 0.3)
    assert manager.publishing.exists()
    trainer, manager = build(tmp_path)
    manager.resume(trainer)
    assert not manager.publishing.exists()
    for name in ("best.pt", "generator.pt"):
        assert torch.load(tmp_path / name, weights_only=True)["step"] == 1


def test_fit_resumes_and_validates(tmp_path, monkeypatch):
    class Validation(list):
        sampling_rate = 22050

    validation = Validation([dict(category="speech", audio=torch.zeros(1, 16))])
    monkeypatch.setattr(RunLogger, "preview", lambda *args: None)
    directory = tmp_path / "checkpoints"
    trainer, manager = build(directory)
    trainer.fit(Draws(), validation, manager, tmp_path, until=2)
    assert trainer.global_step == 2 and manager.best_step is None
    resumed, restored = build(directory)
    resumed.fit(Draws(), validation, restored, tmp_path, resume=True)
    assert resumed.global_step == 6 and resumed.generator.training
    assert restored.best_step in (5, 6)
    assert (directory / "final.pt").exists()
    events = EventAccumulator(str(tmp_path / "tensorboard")).Reload()
    assert [s.step for s in events.Scalars("validation/mel_l1/macro")] == [5, 6]
