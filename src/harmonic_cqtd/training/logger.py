from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
from torch.utils.tensorboard import SummaryWriter

from ..evaluation.pairs import log_mel


def create_run(directory, config, manifest=None):
    root = Path(directory)
    root.mkdir(exist_ok=False, parents=True)
    for name in (
        "checkpoints",
        "validation/audio",
        "validation/spectrograms",
        "evaluation/listening",
        "tensorboard",
    ):
        (root / name).mkdir(parents=True)
    (root / "resolved_config.json").write_text(json.dumps(config, indent=2, default=str))
    env = dict(
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    )
    if manifest:
        raw = Path(manifest).read_bytes()
        (root / "manifest.csv").write_bytes(raw)
        env["manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    (root / "environment.json").write_text(json.dumps(env, indent=2))
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    (root / "git_revision.txt").write_text(git.stdout or "unknown")
    status = subprocess.run(["git", "status", "--short"], capture_output=True, text=True)
    (root / "git_status.txt").write_text(status.stdout)
    for name in ("training.log", "metrics.jsonl"):
        (root / name).touch()
    return root


@contextmanager
def measure_step(device, batch_size=1):
    """Time one complete update. Synchronize CUDA and count peak allocated GPU bytes."""
    device = torch.device(device)
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    metrics = {}
    start = time.perf_counter()
    yield metrics
    if gpu:
        torch.cuda.synchronize(device)
        metrics["gpu_memory_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
    elif sys.platform in ("darwin", "linux"):
        # Lifetime process high-water mark, including allocations before this step.
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        metrics["process_peak_rss_mib"] = rss / (2**20 if sys.platform == "darwin" else 1024)
    elapsed = time.perf_counter() - start
    metrics.update(
        step_seconds=elapsed, steps_per_second=1 / elapsed, examples_per_second=batch_size / elapsed
    )


class RunLogger(SummaryWriter):
    def __init__(self, run_dir: Path, resume_step=None):
        self.root = Path(run_dir)
        purge = None
        if resume_step is not None:
            purge = resume_step + 1
            # Keep the original logs for audit, then remove replayed steps from active logs.
            for name in ("metrics.jsonl", "training.log"):
                path = self.root / name
                if not path.exists():
                    continue
                backup = path.with_name(f"{name}.{time.time_ns()}.bak")
                tmp = path.with_suffix(".tmp")
                with path.open() as old, tmp.open("w") as new:
                    for line in old:
                        if not line.endswith("\n"):
                            continue
                        if name == "metrics.jsonl":
                            step = json.loads(line)["step"]
                        else:
                            step = int(line.split()[0])
                        if step < purge:
                            new.write(line)
                shutil.copyfile(path, backup)
                tmp.replace(path)
        super().__init__(str(self.root / "tensorboard"), purge_step=purge)

    def scalars(self, group, values, step):
        values = {k: float(v) for k, v in values.items() if v is not None}
        for name, value in values.items():
            self.add_scalar(f"{group}/{name}", value, step)
        with (self.root / "metrics.jsonl").open("a") as out:
            print(json.dumps(dict(step=step, group=group, values=values)), file=out)

    def waveform(self, name, audio, sample_rate, step):
        self.add_audio(f"audio/{name}", audio.detach().cpu().reshape(1, -1), step, sample_rate)

    @torch.no_grad()
    def training_step(self, step, losses, generator, discriminator, performance=None):
        """Pass named losses and optional timings after backward, before clearing gradients."""
        self.scalars("loss", losses, step)
        if performance:
            self.scalars("performance", performance, step)
        single = not isinstance(discriminator, (dict, torch.nn.ModuleDict))
        branches = discriminator if not single else {"spectral": discriminator}
        for name, module in [("generator", generator), *branches.items()]:
            norms = [p.grad.norm() for p in module.parameters() if p.grad is not None]
            if norms:
                self.scalars("gradients", {name: torch.stack(norms).norm()}, step)
            for i, scale in enumerate(
                (m for m in module.modules() if hasattr(m, "harmonic_mixer")), 1
            ):
                weight = scale.harmonic_mixer.weight
                if weight.grad is not None:
                    self.scalars("gradients", {f"{name}_mixer_{i}": weight.grad.norm()}, step)
                    if single:
                        self.add_scalar(f"grad/mixer_{i}", weight.grad.norm(), step)
                total = weight.norm().clamp_min(1e-12)
                if single:  # Keep the original single-discriminator dashboard readable.
                    for ratio, block in zip(scale.alignment.ratios, weight.split(2, dim=1)):
                        self.add_scalar(
                            f"harmonic/scale_{i}/H{ratio:g}_weight_norm", block.norm() / total, step
                        )
                self.scalars(
                    f"harmonics/{name}/scale_{i}",
                    {
                        f"H{ratio:g}_weight": block.norm() / total
                        for ratio, block in zip(scale.alignment.ratios, weight.split(2, dim=1))
                    },
                    step,
                )
        with (self.root / "training.log").open("a") as out:
            print(step, {k: float(v) for k, v in losses.items()}, file=out)

    def preview(self, step, name, x, y, sr, mel=None):
        """Save representative validation pairs and identically scaled mel images."""
        from PIL import Image

        if not name or Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid preview name")
        base = self.root / "validation"
        maps = []
        for label, audio in (("original", x), ("reconstructed", y)):
            audio = torch.as_tensor(audio).detach().cpu().float().reshape(-1)
            key = f"{label}_{name}"
            self.waveform(key, audio, sr, step)
            sf.write(base / "audio" / f"{step}_{key}.wav", audio.numpy(), sr, subtype="FLOAT")
            maps.append(log_mel(audio.numpy(), sr, **(mel or {})))
        low, high = np.min(maps), np.max(maps)
        maps.append(abs(maps[0] - maps[1]))
        for label, data in zip(("original_mel", "reconstructed_mel", "spectral_difference"), maps):
            offset = 0 if label == "spectral_difference" else low
            pixels = np.flipud((data - offset) / max(high - low, 1e-8)).copy()
            self.add_image(f"images/{label}_{name}", pixels, step, dataformats="HW")
            Image.fromarray((pixels * 255).astype("uint8")).save(
                base / "spectrograms" / f"{step}_{label}_{name}.png"
            )
