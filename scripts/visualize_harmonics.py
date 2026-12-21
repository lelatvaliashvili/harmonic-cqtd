"""Plot measured response profiles across the candidate fundamental axis."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.io.wavfile import write

from harmonic_codec.discriminators import DiscriminatorCQT, MSSBCQTDConfig
from harmonic_codec.evaluation.harmonic import probes
from harmonic_codec.evaluation.spectral import objective_metrics
from harmonic_codec.representations import CanonicalHCQT, build_alignment
from harmonic_codec.training.logger import RunLogger


def profiles(signals):
    model = DiscriminatorCQT(MSSBCQTDConfig(), 512, 9, 24)
    z = model.compute_cqt(signals)
    grid = np.asarray(model.cqt_transform.frequencies)
    yield "CQT", grid, z.norm(dim=-1).mean(-1)[:, None], ["raw"]
    for mode in ("octave", "rounded", "fractional"):
        alignment = build_alignment(mode)
        aligned, mask = alignment(z, bins_per_octave=24)
        mag = aligned.norm(dim=2).mean(2).masked_fill(~mask, float("nan"))
        yield mode.title(), grid, mag, [f"{r:g}" for r in alignment.ratios]
    hcqt = CanonicalHCQT()
    yield "Canonical", hcqt.center_frequencies()[1].numpy(), hcqt(signals).mean(-1), [
        f"{r:g}" for r in hcqt.ratios]


def plot(data, label, index):
    fig, axes = plt.subplots(5, 3, figsize=(13, 10), layout="constrained",
                             gridspec_kw={"height_ratios": [1.4, 4, 8, 8, 6]})
    for row, (name, grid, values, ratios) in enumerate(data):
        # Linear display grid in Hz, with native bin centers retained in the data.
        visible = (grid >= 150) & (grid <= 310)
        grid = grid[visible]
        levels = values.numpy()[:, :, visible]
        db = 20 * np.log10(np.maximum(levels / np.nanmax(levels[0]), 1e-4))
        edges = np.r_[grid[0]**2/grid[1], grid, grid[-1]**2/grid[-2]]
        edges = (edges[:-1]+edges[1:])/2
        for col, image in enumerate((db[0], db[index], db[index]-db[0])):
            ax = axes[row, col]
            diff = col == 2
            ax.pcolormesh(edges, np.arange(len(ratios)+1)-0.5, image,
                          cmap="RdBu_r" if diff else "viridis",
                          vmin=-18 if diff else -50, vmax=18 if diff else 0)
            ax.axvline(220, color="white" if not diff else "#333333", ls="--", lw=1)
            ax.set_yticks(range(len(ratios)), ratios if col == 0 else [])
            ax.set_xticks([160, 190, 220, 250, 280, 300])
            ax.tick_params(labelbottom=row == 4, length=0)
            if col == 0:
                ax.set_ylabel(name, rotation=0, ha="right", va="center", labelpad=14)
            if row == 0:
                ax.set_title(["Reference", label, "Change in dB"][col], weight="bold")
    fig.suptitle("Harmonic alignment  /  220 Hz fundamental    •    Rows show frequency ratios",
                 fontsize=16, weight="bold")
    fig.supxlabel("Candidate frequency (Hz)   |   Mean magnitude: purple −50 to yellow 0 dB per reference panel"
                  "\nChange: blue −18 to red +18 dB   |   Dashed line: 220 Hz", fontsize=11)
    return fig


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1234)
    a = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(a.seed)
    cases = probes(a.seed)
    data = list(profiles(torch.stack(list(cases.values()))[:, None]))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / "seed.txt").write_text(str(a.seed))
    with RunLogger(a.out) as log, (a.out / "metrics.csv").open("w", newline="") as stream:
        for i, (name, audio) in enumerate(cases.items()):
            write(a.out / f"{name}.wav", 24000, audio.numpy())
            log.waveform(name, audio, 24000, 0)
            scores = objective_metrics(cases["reference"], audio)
            if i == 0:
                writer = csv.DictWriter(stream, fieldnames=["signal", *scores])
                writer.writeheader()
            writer.writerow(dict(signal=name, **scores))
            log.scalars(f"probe/{name}", scores, 0)
            if i:
                fig = plot(data, name.replace("_", " "), i)
                fig.savefig(a.out / f"{name}.png", dpi=125)
                log.add_figure(f"alignment/{name}", fig, 0)


if __name__ == "__main__":
    main()
