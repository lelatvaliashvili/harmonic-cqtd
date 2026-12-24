import shutil
import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

from harmonic_cqtd.data.experiment import prepare, ExperimentData, calculate_file_fingerprints
from harmonic_cqtd.data.dataset import train_loader


def fixture(root):
    paths = [f"M4Singer/S{i}#song/000.wav" for i in range(3)]
    paths += [
        f"LibriTTS/{part}/{i}/1/file.wav"
        for i, part in enumerate(("train-clean-100", "dev-clean", "test-clean"))
    ]
    paths += [
        f"musdb18hq/{track}/{stem}.wav"
        for track in ("train/a", "train/b", "test/c")
        for stem in ("bass", "other", "drums", "vocals", "mixture")
    ]
    for i, rel in enumerate(paths):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, np.random.default_rng(i).uniform(-0.5, 0.5, 24000), 22050)
    cfg = yaml.safe_load(open("configs/data/dataset.yaml"))
    cfg.update(validation_tracks=1, validation_singers=1, test_singers=1, evaluation_samples=16384)
    file = root.parent / "tiny.yaml"
    file.write_text(yaml.safe_dump(cfg))
    return file


def test_portable(tmp_path):
    root, out = tmp_path / "audio", tmp_path / "data"
    config = fixture(root)
    prepare(root, out, config)
    a = ExperimentData(root, out)
    assert set((out / "files.list").read_bytes().split(b"\0")[:-1]) == {
        r["path"].encode() for rows in a.rows.values() for r in rows
    }
    assert len(a.rows["generalization"]) == 3
    assert {r["track_id"] for r in a.rows["test"] if r["dataset"] == "musdb18hq"} == {"c"}
    first = list(train_loader(a.dataset("train", 8192), 2, 0, 5))
    val = a.dataset("validation")[0]
    new = root.rename(tmp_path / "moved")
    b = ExperimentData(new, out, a.id)
    assert torch.equal(val["audio"], b.dataset("validation")[0]["audio"])
    for x, y in zip(first[2:], train_loader(b.dataset("train", 8192), 2, 2, 5)):
        assert x["id"] == y["id"] and torch.equal(x["audio"], y["audio"])
    with pytest.raises(ValueError, match="fingerprint"):
        ExperimentData(new, out, "wrong")
    (new / b.rows["train"][0]["path"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="Changed audio"):
        ExperimentData(new, out)
    (out / "test.csv").write_text("")
    with pytest.raises(ValueError, match="Modified manifest"):
        ExperimentData(new, out)


def test_leakage(tmp_path):
    root = tmp_path / "raw"
    config = fixture(root)
    files = sorted(root.glob("M4Singer/*/*.wav"))
    shutil.copyfile(*files[:2])
    with pytest.raises(ValueError, match="Duplicate audio"):
        prepare(root, tmp_path / "out", config)
    config = fixture(root)
    (root / "LibriTTS/test-clean/2").rename(root / "LibriTTS/test-clean/0")
    with pytest.raises(ValueError, match="Identity leakage"):
        prepare(root, tmp_path / "out", config)


def test_quiet_crops_and_split_lengths(tmp_path):
    root, out = tmp_path / "raw", tmp_path / "data"
    config = fixture(root)
    train = root / "LibriTTS/train-clean-100/0/1"
    sf.write(train / "short.wav", np.full(9000, 0.1), 22050)
    sf.write(train / "noise.wav", np.full(24000, 0.0001), 22050)
    dev = root / "LibriTTS/dev-clean/1/1"
    sf.write(dev / "short.wav", np.full(9000, 0.2), 22050)
    # Quiet center, active edges. A louder ending sets the recording gain.
    signal = np.repeat([0.1, 0.0001, 0.5], 16384)
    sf.write(dev / "file.wav", signal, 22050)
    prepare(root, out, config)
    data = ExperimentData(root, out)
    assert sum(r["category"] == "speech" for r in data.rows["train"]) == 2
    assert not any("noise.wav" in r["path"] for r in data.rows["train"])
    val = data.dataset("validation")
    speech = [item for item in val if item["category"] == "speech"]
    assert len(speech) == 1
    assert speech[0]["start_native"] == 0
    assert speech[0]["audio"].max().item() == pytest.approx(0.19, abs=0.001)
    assert data.dataset("train").samples == 8192
    with pytest.raises(ValueError, match="segment length"):
        data.dataset("train", 4096)
