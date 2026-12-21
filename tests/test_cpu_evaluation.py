import pytest
import torch

from harmonic_codec.evaluation.complexity import conv2d_flops
from harmonic_codec.evaluation.harmonic import probes
from harmonic_codec.evaluation.spectral import objective_metrics


def test_signal_controls():
    signals = probes()
    x = signals["reference"]
    assert torch.equal(signals["noise_20db"], probes()["noise_20db"])
    for y in signals.values():
        assert y.square().mean().sqrt().item() == pytest.approx(.15)
    assert objective_metrics(x, x) == dict(si_sdr_db=120, lsd_db=0, mr_stft=0, phase_rad=0)
    assert objective_metrics(x, signals["noise_20db"])["si_sdr_db"] == pytest.approx(20, abs=.1)
    inverted = objective_metrics(x, -x)
    assert inverted["si_sdr_db"] == 120
    assert inverted["phase_rad"] == pytest.approx(torch.pi)
    assert objective_metrics(x, torch.zeros_like(x))["phase_rad"] is None
    with pytest.raises(ValueError):
        objective_metrics(x, x[:-1])


def test_grouped_convolution_count():
    layer = torch.nn.Conv2d(4, 6, 3, groups=2)
    for _ in range(2):
        assert conv2d_flops(layer, torch.ones(1, 4, 5, 5)) == 2*6*3*3*2*3*3


def test_event_roundtrip(tmp_path):
    pytest.importorskip("tensorboard")
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    from harmonic_codec.training.logger import RunLogger
    from harmonic_codec.discriminators import MSSBCQTDConfig, MultiScaleHarmonicCQTD

    model = MultiScaleHarmonicCQTD(
        MSSBCQTDConfig(filters=4, hop_lengths=(128,), n_octaves=(5,), bins_per_octave=(12,)),
        representation_config="fractional",
    )
    generator = torch.nn.Conv1d(1, 1, 1)
    audio = torch.randn(1, 1, 4096) * .1
    loss = model(generator(audio))[0][0].mean()
    loss.backward()
    with RunLogger(tmp_path) as log:
        log.training_step(1, {"generator": loss}, generator, model)
        log.waveform("example", audio, 24000, 1)
    events = EventAccumulator(str(tmp_path/"tensorboard")).Reload()
    assert events.Scalars("harmonic/scale_1/H1_weight_norm")[0].value == 1
    assert events.Scalars("grad/mixer_1")[0].value > 0
    assert "audio/example" in events.Tags()["audio"]


def test_estoi_identity():
    pytest.importorskip("pystoi")
    from harmonic_codec.evaluation.perceptual import estoi
    x = probes()["noise_20db"].double().numpy()
    assert estoi(x, x, 24000) == pytest.approx(1, abs=1e-5)


def test_arithmetic_separates_mixer_and_transform():
    from harmonic_codec.evaluation.complexity import arithmetic
    from harmonic_codec.representations.alignment import build_alignment

    class TinyScale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.alignment = build_alignment({"alignment": "fractional", "ratios": [1, 2]})
            self.harmonic_mixer = torch.nn.Conv2d(4, 2, 1, bias=False)
            self.cnn = torch.nn.Conv2d(2, 1, 1)

        def compute_cqt(self, x):
            z = torch.nn.functional.conv1d(x, x.new_ones(2, 1, 1))
            return z.transpose(1, 2).unsqueeze(2)

        def forward(self, x):
            z, _ = self.alignment(self.compute_cqt(x), 2)
            return self.cnn(self.harmonic_mixer(z.flatten(1, 2)))

    model = torch.nn.Sequential(TinyScale())
    model.discriminators = [model[0]]
    costs = arithmetic(model, torch.ones(1, 1, 8))
    assert costs["cnn_gflops"] == 32 / 1e9
    assert costs["transform_conv_gflops"] == 32 / 1e9
    assert costs["alignment_gflops"] == 128 / 1e9
    assert costs["mixer_gflops"] == 128 / 1e9
    assert costs["representation_partial_gflops"] == 288 / 1e9


def test_pair_timing_protocol(monkeypatch):
    from harmonic_codec.evaluation import complexity

    class Tiny(torch.nn.Module):
        discriminators = ()

        def forward(self, x):
            return [x * 2], []

    clock = iter(range(21))
    monkeypatch.setattr(complexity, "perf_counter", lambda: next(clock))
    calls = []
    medians, raw = complexity.measure(
        Tiny(), torch.ones(1, requires_grad=True), 1, 2,
        paired_forward=lambda: calls.append(torch.is_grad_enabled()),
    )
    assert calls == [False] * 3
    assert raw["discriminator_pair_ms"] == [1000, 1000]
    assert medians["forward_ms"] == 1000
