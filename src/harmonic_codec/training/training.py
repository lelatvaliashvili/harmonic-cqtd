import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
import yaml

from ..vocoders.bigvgan_adapter import BigVGANAdapter, REVISION, upstream
from ..data.dataset import MixedAudio, train_loader
from ..data.manifest import read_csv
from ..discriminators import MultiScaleHarmonicCQTD, MultiScaleSubbandCQTDiscriminator
from ..losses import discriminator_lsgan_loss, generator_lsgan_loss, feature_matching_loss
from .logger import RunLogger


def resolve(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    for name in ("data", "codec", "representation", "discriminator", "training"):
        cfg[name] = yaml.safe_load((path.parent / cfg[name]).read_text())
    data = cfg["data"]
    if data["sampling_rate"] != 24000 or data["channels"] != 1:
        raise ValueError("This pilot requires 24 kHz mono")
    manifest = Path(data["manifest_dir"]) / cfg["profile"] / "selected.csv"
    cfg["manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    cfg["upstream_revision"] = REVISION
    return cfg, read_csv(manifest)


def build(cfg):
    t = cfg["training"]
    torch.manual_seed(t["seed"])
    torch.set_num_threads(t["threads"])
    api = upstream()
    generator = BigVGANAdapter(cfg["codec"])
    disc = cfg["discriminator"]

    if disc["sampling_rate"] != 24000:
        raise ValueError("Discriminator sample rate mismatch")
    mpd_config = api.env.AttrDict({**generator.h, **disc.get("mpd", {})})
    mpd = api.discriminators.MultiPeriodDiscriminator(mpd_config)
    cqt_discriminator = MultiScaleSubbandCQTDiscriminator(disc)
    rep = cfg["representation"]

    if rep["type"] != "cqt":
        variant = MultiScaleHarmonicCQTD(disc, representation_config=rep)
        variant.initialize_from_baseline(cqt_discriminator)
        cqt_discriminator = variant
    return torch.nn.ModuleDict(dict(generator=generator, mpd=mpd, spectral=cqt_discriminator)).to(t["device"])


def pairs(models, x, y):
    real, fake, rf, ff = models["mpd"](x, y)
    r, a = models["spectral"](x)
    f, b = models["spectral"](y)
    return real+r, fake+f, rf+a, ff+b


def update(models, opts, mel, t, x):
    g, d = opts
    generator = models["generator"]
    discriminators = [models["mpd"], models["spectral"]]

    if t["adversarial"] != "least_squares":
        raise ValueError("Unknown adversarial objective")
    g.zero_grad(set_to_none=True)
    y = generator(x).reconstructed_audio
    d.zero_grad(set_to_none=True)
    real, fake, _, _ = pairs(models, x, y.detach())
    ld = discriminator_lsgan_loss(real, fake)
    ld.backward()

    for module in discriminators:
        torch.nn.utils.clip_grad_norm_(module.parameters(), t["gradient_clip_norm"], error_if_nonfinite=True)
    d.step()
    trainable = [p for module in discriminators for p in module.parameters() if p.requires_grad]

    for p in trainable:
        p.requires_grad_(False)

    try:
        _, fake, rf, ff = pairs(models, x, y)
        adv = generator_lsgan_loss(fake)
        fm = feature_matching_loss(rf, ff)
        recon = t["mel_weight"] * mel(x, y)
        lg = adv + fm + recon
        lg.backward()
        torch.nn.utils.clip_grad_norm_(generator.parameters(), t["gradient_clip_norm"], error_if_nonfinite=True)
        g.step()
    finally:
        for p in trainable:
            p.requires_grad_(True)

    return dict(generator=lg.detach(), discriminator=ld.detach(), adversarial=adv.detach(),
                feature_matching=fm.detach(), weighted_mel=recon.detach())


@torch.no_grad()
def validate(models, dataset, log, step, device):
    models.eval()
    errors = {"music": [], "speech": []}
    for i in range(len(dataset)):
        item = dataset[i]
        domain = item["domain"]
        x = item["audio"][None].to(device)
        y = models["generator"](x).reconstructed_audio
        if not errors[domain]:
            log.waveform(domain+"/reference", x, 24000, step)
            log.waveform(domain+"/generated", y, 24000, step)
        errors[domain].append((x-y).abs().mean().item())

    log.scalars("validation/l1", {d: sum(v)/len(v) for d, v in errors.items()}, step)
    models.train()


def train(cfg, rows, out, resume=None, until=None):
    t, data = cfg["training"], cfg["data"]
    end = t["max_steps"] if until is None else until
    train_set = MixedAudio(rows, data["root"], "train", t["segment_samples"], t["seed"])
    val_set = MixedAudio(rows, data["root"], "validation", data["evaluation_samples"])
    models = build(cfg)

    mel = upstream().loss.MultiScaleMelSpectrogramLoss(sampling_rate=24000).to(t["device"])
    discriminators = torch.nn.ModuleList([models["mpd"], models["spectral"]])
    opts = [torch.optim.AdamW(m.parameters(), lr=t["learning_rate"], betas=t["betas"])
            for m in (models["generator"], discriminators)]
    schedules = [torch.optim.lr_scheduler.ExponentialLR(o, t["lr_decay"]) for o in opts]

    start = 0
    if resume:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Checkpoint configuration or manifest changed")
        models.load_state_dict(state["model"])
        for objects, key in ((opts, "optimizers"), (schedules, "schedulers")):
            for obj, saved in zip(objects, state[key]):
                obj.load_state_dict(saved)
        start = state["step"]
    if not start < end <= t["max_steps"]:
        raise ValueError("Require checkpoint step < until <= max_steps")

    out.mkdir(parents=True, exist_ok=False)
    (out/"resolved.json").write_text(json.dumps(cfg, indent=2))

    loader = train_loader(train_set, t["batch_size"], start, end)
    with RunLogger(out) as log:
        for step, batch in enumerate(loader, start+1):
            before = perf_counter()
            values = update(models, opts, mel, t, batch["audio"].to(t["device"]))
            if str(t["device"]).startswith("cuda"):
                torch.cuda.synchronize(t["device"])
            log.add_scalar("timing/gan_update_ms", (perf_counter()-before)*1000, step)
            log.training_step(step, values, models["generator"], models["spectral"])
            for scheduler in schedules:
                scheduler.step()
            if step % t["validation_interval"] == 0 or step == end:
                validate(models, val_set, log, step, t["device"])
            if step % t["checkpoint_interval"] == 0 or step == end:
                torch.save(dict(step=step, config=cfg, model=models.state_dict(),
                                optimizers=[o.state_dict() for o in opts],
                                schedulers=[s.state_dict() for s in schedules]), out/f"step_{step}.pt")
