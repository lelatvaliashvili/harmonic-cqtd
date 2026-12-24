import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from harmonic_cqtd.evaluation.compare import compare
from harmonic_cqtd.evaluation.evaluator import evaluate_checkpoint
from harmonic_cqtd.training.factory import load_experiment
from harmonic_cqtd.vocoders.hifigan_adapter import HiFiGANAdapter
from harmonic_cqtd.vocoders.hifigan_upstream import HIFIGAN_DIR
from harmonic_cqtd.vocoders.inference import load_generator, reconstruct_file


@pytest.mark.skipif(not (HIFIGAN_DIR / "models.py").exists(), reason="Initialize HiFi-GAN")
def test_export(tmp_path):
    settings = dict(experiment=load_experiment("D"), dataset_id="example")
    original = HiFiGANAdapter(settings["experiment"]["generator"]).eval()
    checkpoint = tmp_path / "generator.pt"
    torch.save(dict(settings=settings, generator=original.state_dict(), step=42), checkpoint)
    with pytest.raises(ValueError, match="dataset mismatch"):
        load_generator(checkpoint, expected_dataset_id="other")
    model, _, step = load_generator(checkpoint)
    assert step == 42 and not model.training
    x = torch.randn(1, 1, 2701)
    with torch.no_grad():
        assert torch.equal(original(x), model(x))
    source = tmp_path / "input.wav"
    output = tmp_path / "output.wav"
    sf.write(source, np.random.default_rng(42).normal(0, 0.1, (4802, 2)), 44100)
    assert reconstruct_file(model, source, output) == 2401
    data, rate = sf.read(output)
    assert rate == 22050 and data.shape == (2401,) and np.isfinite(data).all()
    with pytest.raises(FileExistsError):
        reconstruct_file(model, source, output)
    sf.write(source, np.zeros(400), 22050)
    reconstruct_file(model, source, tmp_path / "silence.wav")
    assert not sf.read(tmp_path / "silence.wav")[0].any()


def test_matched_comparison(tmp_path):
    def report(variant, start=0, seed=1234):
        path = tmp_path / f"{variant}.json"
        settings = dict(
            experiment=load_experiment(variant, seed=seed), dataset_id="same", profile={}
        )
        path.write_text(
            json.dumps(
                dict(settings=settings, step=42, split="test", samples=8192, checkpoint="best.pt")
            )
        )
        with path.with_suffix(".jsonl").open("w") as stream:
            for i, score in enumerate([1, None if variant == "D" else 3]):
                print(
                    json.dumps(
                        dict(id=str(i), start=start, category="speech", metrics=dict(f0=score))
                    ),
                    file=stream,
                )
        return path

    a = report("A")
    rows = list(compare([a, report("D")]))
    assert len(rows) == 2
    assert all(r["mean"] == 1 and r["paired"] == 1 and r["total"] == 2 for r in rows)
    for kwargs in (dict(start=123), dict(seed=2)):
        with pytest.raises(ValueError, match="Unmatched"):
            list(compare([a, report("D", **kwargs)]))


@pytest.mark.skipif(not (HIFIGAN_DIR / "models.py").exists(), reason="Initialize HiFi-GAN")
def test_checkpoint_evaluation(tmp_path):
    settings = dict(experiment=load_experiment("A"), dataset_id="example", profile={})
    generator = HiFiGANAdapter(settings["experiment"]["generator"])
    (tmp_path / "checkpoints").mkdir()
    torch.save(
        dict(settings=settings, generator=generator.state_dict(), step=42),
        tmp_path / "checkpoints" / "best.pt",
    )

    class Clips:
        samples = 8192
        sampling_rate = 22050

        def __iter__(self):
            yield dict(id="clip", category="instruments", start_native=17,
                       audio=torch.randn(1, self.samples) * 0.1)

    data = SimpleNamespace(id="example", dataset={"test": Clips()}.__getitem__)
    report = evaluate_checkpoint(data, tmp_path)
    assert report.name == "test-best.pt-42.json"
    summary = json.loads(report.read_text())["summary"]["instruments"]
    clip = json.loads(report.with_suffix(".jsonl").read_text())
    assert clip["start"] == 17 and clip["id"] == "clip"
    assert summary["mel_l1"] == dict(count=1, mean=clip["metrics"]["mel_l1"])
    assert np.isfinite(clip["metrics"]["mr_stft"])
    for label in ("reference", "reconstructed"):
        audio = report.parent / "listening" / report.stem / f"instruments-clip-{label}.wav"
        info = sf.info(audio)
        assert info.frames == Clips.samples and info.samplerate == Clips.sampling_rate
