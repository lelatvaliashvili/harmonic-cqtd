
import argparse
import json
from pathlib import Path

from harmonic_cqtd.data.experiment import ExperimentData, prepare, calculate_file_fingerprints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify"])
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--manifests", type=Path, default=Path("data/manifests/experiment"))
    parser.add_argument("--config", type=Path, default=Path("configs/data/dataset.yaml"))
    parser.add_argument("--expected")
    args = parser.parse_args()
    if args.action == "prepare":
        report = prepare(args.root, args.manifests, args.config)
        print(json.dumps(report["statistics"], indent=2))
        print(calculate_file_fingerprints(args.manifests / "experiment.json"))
    else:
        print(ExperimentData(args.root, args.manifests, args.expected).id)


if __name__ == "__main__":
    main()
