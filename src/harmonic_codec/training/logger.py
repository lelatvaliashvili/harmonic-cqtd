"""Common TensorBoard tags for measurements and future training runs."""
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter


class RunLogger(SummaryWriter):
    def __init__(self, run_dir: Path):
        super().__init__(str(Path(run_dir) / "tensorboard"))

    def scalars(self, group, values, step):
        for name, value in values.items():
            self.add_scalar(f"{group}/{name}", float(value), step)

    def waveform(self, name, audio, sample_rate, step):
        self.add_audio(f"audio/{name}", audio.detach().cpu().reshape(1, -1), step, sample_rate)

    @torch.no_grad()
    def training_step(self, step, losses, generator, discriminator):
        """Call after backward and before clearing gradients."""
        self.scalars("loss", losses, step)
        for name, module in (("generator", generator), ("discriminator", discriminator)):
            norms = [p.grad.norm() for p in module.parameters() if p.grad is not None]
            if norms:
                self.add_scalar(f"grad/{name}", torch.stack(norms).norm(), step)
        for i, scale in enumerate(discriminator.discriminators, 1):
            if not hasattr(scale, "harmonic_mixer"):
                continue
            weight = scale.harmonic_mixer.weight
            group = f"harmonic/scale_{i}"
            if weight.grad is not None:
                self.add_scalar(f"grad/mixer_{i}", weight.grad.norm(), step)
            total = weight.norm().clamp_min(1e-12)
            for ratio, block in zip(scale.alignment.ratios, weight.split(2, dim=1)):
                self.add_scalar(f"{group}/H{ratio:g}_weight_norm", block.norm() / total, step)
