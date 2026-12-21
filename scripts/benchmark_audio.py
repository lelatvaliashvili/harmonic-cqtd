"""Real-clip pilot. Domain labels group results and never enter the discriminator."""
import argparse
import csv
import hashlib
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
import torch

from harmonic_codec.discriminators import MultiScaleHarmonicCQTD, MultiScaleSubbandCQTDiscriminator
from harmonic_codec.evaluation.perceptual import estoi
from harmonic_codec.evaluation.spectral import objective_metrics
from harmonic_codec.evaluation.audio import read
from harmonic_codec.training.logger import RunLogger


def save(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def prepare(manifest, samples):
    clips, checks = [], []
    with manifest.open() as stream:
        for record in csv.DictReader(stream):
            if record["split"] != "pilot":
                continue
            path = Path(record["path"])
            sr, x = read(path)
            if sr != 24000:
                x = resample_poly(x, 24000, sr)
            start = (len(x)-samples)//2
            if start < 0:
                raise ValueError(f"{path} shorter than requested segment")
            x = x[start:start+samples].copy()
            if np.linalg.norm(x) == 0:
                raise ValueError(f"Silent segment in {path}")
            seed = int.from_bytes(hashlib.sha256(record["id"].encode()).digest()[:4], "little")
            noise = np.random.default_rng(seed).standard_normal(len(x))
            y = x + noise * (0.1 * np.linalg.norm(x) / np.linalg.norm(noise))
            scores = objective_metrics(x, y)
            checks.append(dict(**record, original_hz=sr, start_24k=start, samples=samples,
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               corruption="white_noise_20dB", **scores,
                               estoi=estoi(x, y, 24000) if record["domain"] == "speech" else None))
            clips.append(torch.tensor(x, dtype=torch.float32)[None, None])
    if not clips:
        raise ValueError("No pilot records")
    return clips, checks


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("configs/data/demo_pilot.csv"))
    parser.add_argument("--samples", type=int, default=65536)
    args = parser.parse_args()
    torch.manual_seed(1234)
    torch.set_num_threads(4)
    clips, checks = prepare(args.manifest, args.samples)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "noise_control.csv", checks)
    baseline = MultiScaleSubbandCQTDiscriminator().eval()
    rows, reference = [], []
    for mode in ("baseline", "octave", "rounded", "fractional"):
        model = baseline
        if mode != "baseline":
            model = MultiScaleHarmonicCQTD(representation_config=mode).eval()
            model.initialize_from_baseline(baseline)
        model(clips[0])
        for i, x in enumerate(clips):
            start = perf_counter()
            scores = model(x)[0]
            elapsed = (perf_counter()-start)*1000
            if mode == "baseline":
                reference.append(scores)
            error = max((a-b).abs().max().item() for a, b in zip(scores, reference[i]))
            torch.testing.assert_close(scores, reference[i], rtol=1e-5, atol=1e-6)
            rows.append(dict(model=mode, id=checks[i]["id"], domain=checks[i]["domain"],
                             inference_ms=elapsed, max_score_difference=error))
        with RunLogger(args.out/mode) as log:
            for domain in sorted({r["domain"] for r in checks}):
                subset = [r for r in rows if r["domain"] == domain and r["model"] == mode]
                log.add_scalar(f"pilot/{domain}/median_ms", median(r["inference_ms"] for r in subset), 0)
    save(args.out / "real_forward.csv", rows)


if __name__ == "__main__":
    main()
