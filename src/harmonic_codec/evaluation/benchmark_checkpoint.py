"""Measure one checkpoint on a fixed split, separately by domain."""
import csv
import json
from statistics import mean
from time import perf_counter

import numpy as np
import soundfile as sf
import torch

from ..data.dataset import MixedAudio
from ..training.training import build, pairs
from ..training.logger import RunLogger
from .complexity import arithmetic, measure
from .harmonic import probes
from .perceptual import estoi, utmos, UTMOS_SOURCE, UTMOS_MODEL
from .spectral import objective_metrics


def write_rows(path, records):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


@torch.no_grad()
def harmonic_checks(models, device):
    """Known-f0 probes only. Score gaps use the spectral discriminator alone."""
    signals = probes()
    h = torch.arange(1, 9)[:, None] * 220
    t = torch.arange(24000) / 24000
    freq = h.clone().float()
    freq[1:] *= torch.linspace(1.005, 1.03, 7)[:, None]
    shifted = (torch.sin(2*torch.pi*freq*t)/h).sum(0)
    signals["inharmonic"] = shifted * (.15/shifted.square().mean().sqrt())
    scores = {}
    for key, x in signals.items():
        s, _ = models["spectral"](x[None, None].to(device))
        scores[key] = mean(float(v.mean()) for v in s)
    gaps = {key: scores["reference"]-v for key, v in scores.items()}
    x = signals["reference"]
    y = models["generator"](x[None, None].to(device)).reconstructed_audio.cpu().flatten()
    spectrum = torch.fft.rfft(torch.stack([x, y])*torch.hann_window(len(x))).abs().square()
    energy = torch.stack([spectrum[:, k-3:k+4].sum(1) for k in range(220, 1761, 220)], 1)
    peak = 200 + spectrum[1, 200:241].argmax().item()
    return dict(reference_minus_corrupted=gaps, peak_near_220_hz=peak,
                local_peak_error_cents=1200*np.log2(peak/220),
                partial_energy_mae_db=float((10*energy.clamp_min(1e-12).log10()).diff(dim=0).abs().mean()))


def benchmark(cfg, rows, checkpoint, out, split="validation", repeats=3, *, include_utmos=False):
    if split not in ("validation", "test") or repeats < 1:
        raise ValueError("Choose validation or test and positive repeat count")
    data, t = cfg["data"], cfg["training"]
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if state["config"] != cfg:
        raise ValueError("Checkpoint does not match configuration and manifest")
    dataset = MixedAudio(rows, data["root"], split, data["evaluation_samples"])
    models = build(cfg)
    models.load_state_dict(state["model"])
    step = state["step"]
    del state
    models.eval()
    out.mkdir(parents=True, exist_ok=False)
    (out/"resolved.json").write_text(json.dumps(cfg, indent=2))
    device = t["device"]
    spectral = models["spectral"]
    sample = dataset[0]["audio"][None, :, :t["segment_samples"]].to(device)
    costs = arithmetic(spectral, sample)
    complexity = {"samples": sample.shape[-1], "step": step, "split": split,
                  "spectral_conv2d_gflops": costs["cnn_gflops"] + costs["mixer_gflops"], **costs}
    for key, module in models.items():
        complexity[key+"_parameters"] = sum(p.numel() for p in module.parameters() if p.requires_grad)
    if sample.device.type in ("cpu", "cuda"):
        with torch.no_grad():
            generated = models["generator"](sample).reconstructed_audio
        medians, raw = measure(
            spectral, sample.requires_grad_(), 1, repeats,
            paired_forward=lambda: pairs(models, sample, generated),
        )
        complexity.update(medians)
        (out/"timings.json").write_text(json.dumps(raw))
    (out/"complexity.json").write_text(json.dumps(complexity, indent=2))
    (out/"harmonic.json").write_text(json.dumps(harmonic_checks(models, device), indent=2))
    if include_utmos:
        (out/"utmos.json").write_text(json.dumps({"source": UTMOS_SOURCE, "model": UTMOS_MODEL}))
    records = []
    with torch.no_grad(), RunLogger(out) as log:
        log.scalars("benchmark", {k: v for k, v in complexity.items()
                                  if k not in ("step", "split")}, step)
        for i in range(len(dataset)):
            item = dataset[i]
            x = item["audio"][None].to(device)
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            start = perf_counter()
            estimate = models["generator"](x).reconstructed_audio
            if x.is_cuda:
                torch.cuda.synchronize(x.device)
            elapsed = perf_counter()-start
            ref, pred = x.cpu().flatten().numpy(), estimate.cpu().flatten().numpy()
            values = objective_metrics(ref, pred)
            if include_utmos:
                values["utmos"] = utmos(pred, 24000) if item["domain"] == "speech" else None
            intelligibility, reason = None, ""
            if item["domain"] == "speech":
                try:
                    intelligibility = estoi(ref, pred, 24000)
                except ValueError as exc:
                    reason = str(exc)
            for label, wav in (("reference", ref), ("generated", pred)):
                sf.write(out/f"{item['id']}_{label}.wav", wav, 24000, subtype="FLOAT")
            records.append(dict(id=item["id"], domain=item["domain"], start_native=item["start_native"],
                                **values, estoi=intelligibility, generator_rtf=elapsed*24000/len(ref),
                                estoi_note=reason))
        write_rows(out/"metrics.csv", records)
        summary = {}
        for domain in ("speech", "music"):
            group = [r for r in records if r["domain"] == domain]
            fields = {}
            for k in (*values, "generator_rtf", "estoi"):
                vals = [r[k] for r in group if r[k] is not None]
                if vals:
                    fields[k] = mean(vals)
                    fields[k+"_count"] = len(vals)
            summary[domain] = fields
            log.scalars(f"{split}/{domain}", fields, step)
        (out/"summary.json").write_text(json.dumps(summary, indent=2))
    return records
