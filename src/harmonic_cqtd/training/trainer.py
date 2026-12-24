"""Train and validate a generator with configurable discriminator branches."""

from collections import defaultdict
from itertools import repeat
from statistics import mean

import torch
from torch.nn import functional as F
import yaml

from ..data.dataset import train_loader
from .checkpoint import stop_requests
from .logger import RunLogger, measure_step
from ..losses import discriminator_lsgan_loss, generator_lsgan_loss, feature_matching_loss
from ..vocoders.hifigan_upstream import ROOT_DIR


def resolve_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable. Check your GPU allocation and PyTorch installation."
        )
    return requested


def load_profile(name="cpu_smoke", path=ROOT_DIR / "configs/training/hifigan_v2.yaml"):
    with open(path) as file:
        settings = yaml.safe_load(file)
    if name not in settings["profiles"]:
        raise ValueError(f"Unknown training profile: {name}")
    return {"profile": name, **settings["shared"], **settings["profiles"][name]}


def _backward_and_step(loss, optimizer):
    if not torch.isfinite(loss):
        raise FloatingPointError("Non-finite loss before optimizer step")
    loss.backward()
    gradients = [
        p.grad for group in optimizer.param_groups for p in group["params"] if p.grad is not None
    ]
    if not gradients:
        raise RuntimeError("Loss is disconnected from the optimizer parameters")
    norm = torch.stack([g.detach().norm() for g in gradients]).norm()
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite gradient before optimizer step")
    optimizer.step()


class GANTrainer:
    """The factory selects the branches. Each branch accepts (real, fake) waveforms."""

    def __init__(self, generator, discriminators, mel_loss_transform, config):
        self.config = config
        self.device = torch.device(config["device"])
        self.generator = generator.to(self.device)
        self.discriminators = discriminators.to(self.device)
        self.mel_loss_transform = mel_loss_transform.to(self.device)
        self.global_step = 0

        # Move models before creating optimizers so they reference the right parameters.
        options = dict(
            lr=config["learning_rate"],
            betas=tuple(config["betas"]),
            weight_decay=config["weight_decay"],
        )
        self.optimizer_g = torch.optim.AdamW(self.generator.parameters(), **options)
        self.optimizer_d = torch.optim.AdamW(self.discriminators.parameters(), **options)

        # As in HiFi-GAN train.py:71-72, 220-221, decay both rates once per epoch.
        self.scheduler_g = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer_g, gamma=config["lr_decay"]
        )
        self.scheduler_d = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer_d, gamma=config["lr_decay"]
        )

    # Training recipe follows Kong et al., HiFi-GAN train.py:126–156.
    # https://github.com/jik876/hifi-gan/blob/4769534d45265d52a904b850da5a622601885777/train.py#L126-L156
    # Local implementation loops over paired branches and freezes D parameters during G.
    def update_discriminator(self, real, fake):
        self.optimizer_d.zero_grad(set_to_none=True)
        losses = {}
        for name, branch in self.discriminators.items():
            # Only D learns from this pass. Keep the original fake graph for G.
            r, f, _, _ = branch(real, fake.detach())
            losses[f"discriminator_{name}"] = discriminator_lsgan_loss(r, f)
        total = sum(losses.values())
        _backward_and_step(total, self.optimizer_d)
        losses["discriminator_total"] = total
        return {key: value.detach() for key, value in losses.items()}

    def update_generator(self, real, fake):
        self.optimizer_g.zero_grad(set_to_none=True)
        trainable = [p for p in self.discriminators.parameters() if p.requires_grad]
        for p in trainable:
            p.requires_grad_(False)
        try:
            losses = {}
            for name, branch in self.discriminators.items():
                # D has changed. Recompute its outputs without detaching fake.
                _, scores, real_maps, fake_maps = branch(real, fake)
                losses[f"adversarial_{name}"] = generator_lsgan_loss(scores)
                # Our feature_matching_loss already includes the factor of two.
                losses[f"feature_matching_{name}"] = feature_matching_loss(real_maps, fake_maps)
            mel = F.l1_loss(self.mel_loss_transform(fake), self.mel_loss_transform(real))
            losses["mel_weighted"] = self.config["mel_weight"] * mel
            total = sum(losses.values())
            _backward_and_step(total, self.optimizer_g)
            losses.update(generator_total=total, mel_reconstruction=mel)
            return {key: value.detach() for key, value in losses.items()}
        finally:
            # Leave previously frozen parameters alone, even if backward failed.
            for p in trainable:
                p.requires_grad_(True)

    def train_step(self, batch):
        self.generator.train()
        self.discriminators.train()
        real = batch["audio"].to(self.device)
        self.optimizer_g.zero_grad(set_to_none=True)
        fake = self.generator(real)
        if fake.shape != real.shape:
            raise ValueError("Generator output and reference must have matching shapes")
        metrics = self.update_discriminator(real, fake)
        metrics.update(self.update_generator(real, fake))
        self.global_step += 1
        interval = self.config["steps_per_epoch"]
        if interval and self.global_step % interval == 0:
            self.scheduler_g.step()
            self.scheduler_d.step()
        return metrics

    @torch.no_grad()
    def validate(self, dataset, logger, stop=()):
        """Average full-band mel L1 across categories without updating parameters."""
        generator = self.generator
        was_training = generator.training
        generator.eval()
        errors = defaultdict(list)
        try:
            for item in dataset:
                if stop:
                    return None
                cat = item["category"]
                x = item["audio"].unsqueeze(0).to(self.device)
                y = generator(x)
                mel = self.mel_loss_transform
                loss = (mel(x) - mel(y)).abs().mean()
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite validation loss")
                if not errors[cat]:
                    logger.preview(self.global_step, cat, x, y, dataset.sampling_rate)
                errors[cat].append(loss.item())
            scores = {cat: mean(values) for cat, values in errors.items()}
            scores["macro"] = mean(scores.values())
            logger.scalars("validation/mel_l1", scores, self.global_step)
            logger.flush()
            return scores["macro"]
        finally:
            generator.train(was_training)

    def fit(self, train_data, validation_data, checkpoints, run_dir, *, resume=False, until=None):
        """Run complete GAN steps, validation, logging and checkpoint recovery."""
        cfg = self.config
        end = cfg["max_steps"] if until is None else until
        if not 0 < end <= cfg["max_steps"]:
            raise ValueError("Choose a positive end step within the profile budget")
        resume_step = None
        if resume:
            checkpoints.resume(self)
            resume_step = self.global_step
            if resume_step == end and not checkpoints.pending_validation:
                print("Requested end step already completed.")
                return
            if resume_step > end:
                raise ValueError(
                    "Choose an end step after the checkpoint within the profile budget"
                )

        if cfg["fixed_training_crop"]:
            first = next(iter(train_loader(train_data, cfg["batch_size"], 0, 1)))
            batches = repeat(first, end - self.global_step)
        else:
            batches = train_loader(train_data, cfg["batch_size"], self.global_step, end)

        with stop_requests() as stop, RunLogger(run_dir, resume_step=resume_step) as logger:
            if checkpoints.pending_validation:
                score = self.validate(validation_data, logger, stop)
                if score is None:
                    return
                checkpoints.save(self, score, reason="resumed validation")
            for batch in batches:
                if stop and self.global_step:
                    if self.global_step != checkpoints.last_saved_step:
                        checkpoints.save(self, reason=stop[0])
                    break
                rates = dict(
                    generator=self.optimizer_g.param_groups[0]["lr"],
                    discriminator=self.optimizer_d.param_groups[0]["lr"],
                )
                with measure_step(self.device, cfg["batch_size"]) as perf:
                    losses = self.train_step(batch)
                step = self.global_step
                validation_due = step % cfg["validation_interval"] == 0 or step == cfg["max_steps"]
                if stop:
                    checkpoints.save(self, reason=stop[0], pending_validation=validation_due)
                    break
                if step % cfg["logging_interval"] == 0:
                    logger.training_step(step, losses, self.generator, self.discriminators, perf)
                    logger.scalars("learning_rate", rates, step)
                    print("Step", step, "mel L1", losses["mel_reconstruction"].item(), flush=True)
                score = None
                if validation_due:
                    score = self.validate(validation_data, logger, stop)
                if stop or validation_due or checkpoints.due(step) or step == end:
                    reason = stop[0] if stop else "scheduled"
                    checkpoints.save(
                        self, score, reason, pending_validation=validation_due and score is None
                    )
                if stop:
                    break
            if stop:
                print("Stop requested", stop[0], "last completed step", self.global_step)
