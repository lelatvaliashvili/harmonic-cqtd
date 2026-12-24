import json
import numpy as np
import pytest
import torch

pytest.importorskip("librosa")
pytest.importorskip("tensorboard")
pytest.importorskip("pystoi")
pytest.importorskip("soxr")
import soundfile as sf
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from harmonic_cqtd.data.categories import select_categories
from harmonic_cqtd.data.dataset import MixedAudio
from harmonic_cqtd.evaluation.report import benchmark, listening_results
from harmonic_cqtd.evaluation.pairs import evaluate_pair
from harmonic_cqtd.training.logger import create_run, RunLogger, measure_step


def test_tone():
    t = np.arange(12000) / 24000
    x = np.sin(2 * np.pi * 220 * t)
    scores = evaluate_pair(x, x, 24000, "instrumental", monophonic=True)
    for name in ("mel_l1", "f0_rmse_hz", "voicing_error"):
        assert scores[name] == 0
    assert scores["estoi"] is None
    y = np.sin(2 * np.pi * 240 * t)
    changed = evaluate_pair(x, y, 24000, "instrumental", monophonic=True)
    assert 15 < changed["f0_rmse_hz"] < 25
    assert "harmonic_energy_mae_db" not in changed


def test_records(tmp_path):
    root = create_run(tmp_path / "run", {"sampling_rate": 24000})
    with pytest.raises(FileExistsError):
        create_run(root, {})
    x = np.sin(np.arange(8192) * 0.1)
    model = torch.nn.Linear(2, 1)
    with RunLogger(root) as log:
        with measure_step("cpu") as perf:
            model(torch.ones(2)).sum().backward()
        log.training_step(1, {"generator_total": 1}, model, {"mpd": model}, perf)
        benchmark(log, [("a", "instrumental", x, x, 24000, False)], 1)
    events = EventAccumulator(str(root / "tensorboard")).Reload().Tags()
    assert {
        "loss/generator_total",
        "gradients/mpd",
        "performance/step_seconds",
        "validation/instrumental/mel_l1",
    } <= set(events["scalars"])
    assert len(events["images"]) == 3 and len(events["audio"]) == 2
    path = root / "evaluation/validation_1"
    assert json.loads((path / "summary.json").read_text())["instrumental"]["mean"]["mel_l1"] == 0
    form = tmp_path / "ratings.csv"
    form.write_text("file,quality_1_to_5\n0000_A.wav,4\n0000_B.wav,4\n")
    assert listening_results(path, [form])["reference"]["mean"] == 4


def test_categories(tmp_path):
    for track in range(50):
        directory = tmp_path / "musdb18hq" / ("test" if track == 0 else "train") / str(track)
        directory.mkdir(parents=True)
        for stem in ("mixture", "vocals", "other"):
            sf.write(directory / (stem + ".wav"), np.ones(1000), 8000)
    cfg = dict(
        root=tmp_path,
        seed=5,
        min_seconds=0.1,
        categories=["instrumental", "polyphonic", "singing"],
        counts=dict(train=1, validation=1, test=1),
    )
    rows = select_categories(cfg)
    assert len(rows) == 9 and select_categories(cfg) == rows
    ds = MixedAudio(rows, tmp_path, "train", 600, sampling_rate=6000)
    assert {ds[i]["category"] for i in range(3)} == set(cfg["categories"])
    assert ds[0]["audio"].shape == (1, 600)
    cfg["counts"]["test"] = 2
    with pytest.raises(ValueError, match="available"):
        select_categories(cfg)
