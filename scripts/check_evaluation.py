"""Exercise validation with a low-pass filter, without training or using test audio."""

import argparse
import json
from pathlib import Path
from scipy.signal import butter, sosfilt
from harmonic_cqtd.data.dataset import MixedAudio
from harmonic_cqtd.data.manifest import read_csv
from harmonic_cqtd.training.logger import create_run, RunLogger
from harmonic_cqtd.evaluation.report import benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/manifests/smoke_test"))
    parser.add_argument(
        "--out", type=Path, default=Path("runs/evaluation_check/lowpass_3khz/seed_1234")
    )
    args = parser.parse_args()
    manifest = args.manifest_dir / "selected.csv"
    cfg = json.loads((args.manifest_dir / "settings.json").read_text())
    sr = cfg["sampling_rate"]
    ds = MixedAudio(read_csv(manifest), cfg["root"], "validation", 3 * sr, cfg["seed"], sr)
    filt = butter(4, 3000, fs=sr, output="sos")

    def pairs():
        for item in ds:
            x = item["audio"][0].numpy()
            yield item["id"], item["category"], x, sosfilt(filt, x), sr, item[
                "category"
            ] == "speech"

    cfg["condition"] = "3 kHz low-pass filter, no trained model"
    with RunLogger(create_run(args.out, cfg, manifest)) as logger:
        print(benchmark(logger, pairs(), 0, cfg["seed"]))


if __name__ == "__main__":
    main()
