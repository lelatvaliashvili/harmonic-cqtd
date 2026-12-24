"""Save GAN updates and recover a run after interruption."""

from contextlib import contextmanager
import json
from pathlib import Path
import pickle
import random
import shutil
import signal
import warnings
import zipfile

import numpy as np
import torch


@contextmanager
def stop_requests():
    """Defer SIGINT/SIGTERM handling until both optimizers have finished."""
    requests = []

    def request_stop(number, frame):
        requests.append(signal.Signals(number).name)

    previous = {}
    try:
        for number in (signal.SIGINT, signal.SIGTERM):
            previous[number] = signal.signal(number, request_stop)
        yield requests
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _copy(source, destination):
    tmp = destination.with_suffix(".tmp")
    shutil.copyfile(source, tmp)
    tmp.replace(destination)


def _read(path):
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise zipfile.BadZipFile("Checkpoint CRC mismatch")
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "settings" not in state:
        raise ValueError(f"Invalid checkpoint {path}")
    return state


class CheckpointManager:
    components = (
        "generator",
        "discriminators",
        "optimizer_g",
        "optimizer_d",
        "scheduler_g",
        "scheduler_d",
    )

    def __init__(self, directory, settings):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.settings = settings
        self.cfg = settings["profile"]
        for key in (
            "checkpoint_interval",
            "milestone_interval",
            "keep_milestones",
            "steps_per_epoch",
            "validation_interval",
            "logging_interval",
        ):
            if not isinstance(self.cfg[key], int) or self.cfg[key] < 1:
                raise ValueError(f"Expected a positive integer for {key}")

        self.latest = self.directory / "latest.pt"
        self.previous = self.directory / "previous.pt"
        self.publishing = self.directory / ".publishing"
        self.best = float("inf")
        self.best_step = None
        self.pending_validation = False
        self.rotate = False
        self.last_saved_step = None

    def due(self, step):
        return (
            step % self.cfg["checkpoint_interval"] == 0
            or step % self.cfg["milestone_interval"] == 0
        )

    def _record(self, **event):
        with (self.directory / "history.jsonl").open("a") as out:
            print(json.dumps(event), file=out)

    def save(self, trainer, score=None, reason="scheduled", pending_validation=False):
        step = trainer.global_step
        if score is not None and score < self.best:
            self.best, self.best_step = score, step
        self.pending_validation = pending_validation

        name, keys, pos, gaussian, cached = np.random.get_state()
        state = dict(
            settings=self.settings,
            step=step,
            best=self.best,
            best_step=self.best_step,
            pending_validation=pending_validation,
            rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            numpy_rng=(name, keys.tolist(), pos, gaussian, cached),
            cuda=torch.cuda.get_rng_state_all() if trainer.device.type == "cuda" else [],
        )
        for key in self.components:
            state[key] = getattr(trainer, key).state_dict()

        tmp = self.latest.with_suffix(".tmp")
        torch.save(state, tmp)

        # A marker lets resume finish copying best, milestone or final files after a kill.
        self.publishing.write_text(str(step))
        if self.rotate and self.latest.exists():
            self.latest.replace(self.previous)
        tmp.replace(self.latest)
        self.rotate = True
        self.last_saved_step = step

        if not pending_validation:
            self._publish(state)
        self.publishing.unlink(missing_ok=True)

        self._record(
            action="save",
            step=step,
            reason=reason,
            best_step=self.best_step,
            best=self.best if self.best_step is not None else None,
            validation=score,
        )

    def _publish(self, state):
        step = state["step"]
        if self.best_step == step:
            _copy(self.latest, self.directory / "best.pt")
            tmp = self.directory / "generator.tmp"
            torch.save(dict(settings=self.settings, step=step, generator=state["generator"]), tmp)
            tmp.replace(self.directory / "generator.pt")
        if step % self.cfg["milestone_interval"] == 0:
            folder = self.directory / "milestones"
            folder.mkdir(exist_ok=True)
            _copy(self.latest, folder / f"step_{step:09d}.pt")
            milestones = sorted(
                p for p in folder.glob("step_*.pt") if len(p.stem) == 14 and p.stem[5:].isdigit()
            )
            for old in milestones[: -self.cfg["keep_milestones"]]:
                old.unlink()
        if step == self.cfg["max_steps"]:
            _copy(self.latest, self.directory / "final.pt")

    def resume(self, trainer):
        for path in (self.latest, self.previous):
            try:
                state = _read(path)
            except (
                OSError,
                EOFError,
                RuntimeError,
                pickle.UnpicklingError,
                zipfile.BadZipFile,
            ) as exc:
                if path == self.previous:
                    raise RuntimeError("No readable latest or previous checkpoint") from exc
                warnings.warn(f"Cannot read latest.pt ({exc}). Trying previous.pt.", RuntimeWarning)
                continue

            # A different experiment must never trigger recovery from an older file.
            if state["settings"] != self.settings:
                raise ValueError("Checkpoint settings mismatch")
            break
        for key in self.components:
            getattr(trainer, key).load_state_dict(state[key])
        trainer.global_step = state["step"]
        self.best = state["best"]
        self.best_step = state["best_step"]
        self.pending_validation = state["pending_validation"]
        self.rotate = path == self.latest
        self.last_saved_step = trainer.global_step
        if self.publishing.exists():
            if self.rotate and not self.pending_validation:
                self._publish(state)
            self.publishing.unlink()
        torch.set_rng_state(state["rng"])
        random.setstate(state["python_rng"])
        name, keys, pos, gaussian, cached = state["numpy_rng"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
        if state["cuda"]:
            torch.cuda.set_rng_state_all(state["cuda"])
        self._record(action="resume", step=trainer.global_step, source=path.name)
        print(f"Restored {path.name} at step {trainer.global_step}", flush=True)
