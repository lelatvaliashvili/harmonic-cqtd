from pathlib import Path
import numpy as np
import pytest
import torch
import yaml

sf = pytest.importorskip("soundfile")
from harmonic_codec.data.manifest import scan, select, rank, validate, write_csv, read_csv
from harmonic_codec.data.dataset import MixedAudio, train_loader

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fixtures(tmp_path):
    def create(path, sr, stereo=False):
        path.parent.mkdir(parents=True, exist_ok=True)
        wave = np.random.default_rng(42).normal(0, .05, sr*3)
        sf.write(path, np.stack([wave, wave*.5], -1) if stereo else wave, sr)

    for i, folder in enumerate(("train-clean-100", "dev-clean", "test-clean")):
        create(tmp_path/"LibriTTS"/folder/str(i)/"ch"/"test.wav", 24000)
    for validation in (True, False):
        name = next(str(i) for i in range(500) if (int(rank(str(i), 1234), 16)%100 < 15) == validation)
        create(tmp_path/"musdb18hq/train"/name/"mixture.wav", 44100, True)
    create(tmp_path/"musdb18hq/test/heldout/mixture.wav", 44100, True)
    create(tmp_path/"musdb18hq/test/heldout/vocals.wav", 44100)
    rows = scan(tmp_path)
    assert len(rows) == 6
    counts = dict(train=1, validation=1, test=1)
    chosen = select(rows, counts, 42)
    assert chosen == select(list(reversed(rows)), counts, 42)
    write_csv(tmp_path/"selected.csv", chosen)
    return read_csv(tmp_path/"selected.csv")


def test_splits_and_crops(fixtures, tmp_path):
    from harmonic_codec.data.manifest import upstream_lists
    upstream_lists(tmp_path, fixtures)
    for line in (tmp_path/"train.txt").read_text().splitlines():
        assert (tmp_path/(line+".wav")).is_file()
    with pytest.raises(ValueError, match="leakage"):
        validate(fixtures + [dict(fixtures[0], split="test", id="other", path="other.wav")])
    data = MixedAudio(fixtures, tmp_path, "train", 8192)
    batch = next(iter(train_loader(data, 2, 0, 1)))
    assert batch["domain"] == ["speech", "music"]
    assert batch["audio"].shape == (2, 1, 8192)
    resume = next(iter(train_loader(data, 1, 1, 2)))
    torch.testing.assert_close(batch["audio"][1], resume["audio"][0])
    val = MixedAudio(fixtures, tmp_path, "validation", 72000)
    assert val[1]["audio"].shape == (1, 72000)
    assert val[1]["id"] != batch["id"][1]


@pytest.fixture
def pilot(fixtures, tmp_path):
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("tensorboard")
    if not (ROOT/"external/BigVGAN/bigvgan.py").exists():
        pytest.skip("Optional pinned BigVGAN checkout missing")
    from harmonic_codec.training.training import resolve
    path = ROOT/"configs/experiments/pilot_fractional.yaml"
    spec = yaml.safe_load(path.read_text())
    for name in ("training", "representation", "discriminator", "codec"):
        spec[name] = str((path.parent/spec[name]).resolve())
    data = yaml.safe_load((path.parent/spec["data"]).read_text())
    data.update(root=str(tmp_path), manifest_dir=str(tmp_path.parent), evaluation_samples=8192)
    (tmp_path/"data.yaml").write_text(yaml.safe_dump(data))
    spec.update(data="data.yaml", profile=tmp_path.name)
    (tmp_path/"experiment.yaml").write_text(yaml.safe_dump(spec))
    return resolve(tmp_path/"experiment.yaml")


def test_checkpoint_resume(pilot, tmp_path):
    from harmonic_codec.training.training import train
    cfg, rows = pilot
    train(cfg, rows, tmp_path/"first", until=1)
    train(cfg, rows, tmp_path/"resume", resume=tmp_path/"first/step_1.pt", until=2)
    train(cfg, rows, tmp_path/"straight", until=2)
    def state(folder):
        return torch.load(tmp_path/folder/"step_2.pt", weights_only=True)["model"]
    torch.testing.assert_close(state("resume"), state("straight"), rtol=0, atol=0)


def test_matched_models_and_benchmark(pilot, tmp_path):
    from harmonic_codec.training.training import build, train
    from harmonic_codec.evaluation.benchmark_checkpoint import benchmark
    from harmonic_codec.vocoders.bigvgan_adapter import upstream
    cfg, rows = pilot
    baseline = dict(cfg, representation={"type": "cqt"}, name="baseline")
    a, b = build(baseline), build(cfg)
    torch.testing.assert_close(a["generator"].state_dict(), b["generator"].state_dict())
    torch.testing.assert_close(a["mpd"].state_dict(), b["mpd"].state_dict())
    x = torch.randn(1, 1, 8192)*.1
    torch.testing.assert_close(a["spectral"](x), b["spectral"](x), atol=0, rtol=0)
    api = upstream()
    h = api.env.AttrDict(dict(a["generator"].h))
    h.update(cqtd_filters=8, cqtd_in_channels=1, cqtd_out_channels=1)
    upstream_scale = api.discriminators.DiscriminatorCQT(h, 512, 9, 24)
    local = a["spectral"].discriminators[0]
    upstream_scale.load_state_dict(local.state_dict())
    torch.testing.assert_close(upstream_scale(x), local(x), atol=0, rtol=0)
    for spec in (baseline, cfg):
        out = tmp_path/spec["name"]
        train(spec, rows, out, until=1)
        records = benchmark(spec, rows, out/"step_1.pt", out/"eval", repeats=1)
        assert [r["domain"] for r in records] == ["speech", "music"]
        assert records[1]["estoi"] is None
        assert (out/"eval/complexity.json").is_file()


def test_prepare_cli(fixtures, tmp_path):
    import subprocess
    import sys

    cfg = yaml.safe_load((ROOT/"configs/data/mixed_24k.yaml").read_text())
    cfg.update(root=str(tmp_path), manifest_dir=str(tmp_path/"manifests"))
    cfg["profiles"]["fixture"] = {"train": 1, "validation": 1, "test": 1}
    config = tmp_path/"fixture.yaml"
    config.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, str(ROOT/"scripts/prepare_dataset.py"),
           "--config", str(config), "--profile", "fixture"]
    subprocess.run([*cmd, "--inspect-only"], check=True)
    assert not (tmp_path/"manifests").exists()
    subprocess.run(cmd, check=True)
    out = tmp_path/"manifests/fixture"
    assert read_csv(out/"selected.csv") == fixtures
    for split in ("train", "validation", "test"):
        rows = read_csv(out/f"{split}.csv")
        assert {r["domain"] for r in rows} == {"music", "speech"}
        assert [s+".wav" for s in (out/f"{split}.txt").read_text().splitlines()] == [
            r["path"] for r in rows]


def test_losses_match_pinned_bigvgan(pilot):
    from harmonic_codec.vocoders.bigvgan_adapter import upstream
    from harmonic_codec.losses import (
        discriminator_lsgan_loss, generator_lsgan_loss, feature_matching_loss,
    )
    original = upstream().loss
    real = [torch.randn(2, n, requires_grad=True) for n in (3, 5)]
    fake = [torch.randn_like(t, requires_grad=True) for t in real]
    rf, ff = [[r, r*3] for r in real], [[f, f*3] for f in fake]
    for local, reference in [
        (discriminator_lsgan_loss(real, fake), original.discriminator_loss(real, fake)[0]),
        (generator_lsgan_loss(fake), original.generator_loss(fake)[0]),
        (feature_matching_loss(rf, ff), original.feature_loss(rf, ff)),
    ]:
        torch.testing.assert_close(local, reference)
        torch.testing.assert_close(torch.autograd.grad(local, fake, retain_graph=True), torch.autograd.grad(reference, fake))
