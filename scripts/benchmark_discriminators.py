"""Run each CPU model in a separate process for comparable peak RSS."""
import argparse
import csv
import json
import platform
import resource
import subprocess
import sys
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

MODES = ("baseline", "octave", "rounded", "fractional")


def worker(a):
    import torch
    from harmonic_codec.discriminators import (
        MSSBCQTDConfig, MultiScaleHarmonicCQTD, MultiScaleSubbandCQTDiscriminator,
    )
    from harmonic_codec.evaluation.complexity import arithmetic, measure

    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    cfg = MSSBCQTDConfig(filters=a.filters)
    x = torch.randn(1, 1, a.samples, requires_grad=True)
    model = MultiScaleSubbandCQTDiscriminator(cfg)
    if a.mode != "baseline":
        variant = MultiScaleHarmonicCQTD(cfg, representation_config=a.mode)
        variant.initialize_from_baseline(model)
        model = variant
    medians, raw = measure(model, x, a.warmup, a.repeats)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    costs = arithmetic(model, x)
    row = dict(model=a.mode, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
               conv2d_gflops=costs["cnn_gflops"] + costs["mixer_gflops"], **costs,
               process_peak_mib=peak/(2**20 if sys.platform == "darwin" else 1024), **medians)
    (a.out / f"{a.mode}.json").write_text(json.dumps(
        dict(summary=row, timings=raw, config=asdict(cfg)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=MODES, help=argparse.SUPPRESS)
    for name, default in dict(samples=8192, filters=128, warmup=1, repeats=3,
                              threads=4, seed=1234).items():
        parser.add_argument("--"+name, type=int, default=default)
    a = parser.parse_args()
    if min(a.samples, a.filters, a.repeats, a.threads) < 1 or a.warmup < 0:
        parser.error("Use positive settings and non-negative warmup")
    if a.mode:
        return worker(a)
    a.out.mkdir(parents=True, exist_ok=False)
    metadata = dict(args=vars(a), platform=platform.platform(), python=sys.version,
                    versions={p: version(p) for p in ("torch", "torchaudio", "nnAudio", "numpy")})
    (a.out / "settings.json").write_text(json.dumps(metadata, default=str, indent=2))
    rows = []
    for mode in MODES:
        subprocess.run([sys.executable, __file__, *sys.argv[1:], "--mode", mode],
                       check=True, stdout=subprocess.DEVNULL)
        row = json.loads((a.out / f"{mode}.json").read_text())["summary"]
        rows.append(row)
        print(row, flush=True)
    with (a.out / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    from harmonic_codec.training.logger import RunLogger
    for row in rows:
        with RunLogger(a.out / row["model"]) as log:
            log.scalars("benchmark", {k: v for k, v in row.items() if k != "model"}, 0)


if __name__ == "__main__":
    main()
