"""Small paired branches let us check optimizer isolation without GPU or audio files."""

import pytest
import torch
from torch import nn

from harmonic_cqtd.discriminators.adapters import PairedDiscriminatorAdapter
from harmonic_cqtd.training.trainer import GANTrainer, load_profile


class TinyBranch(nn.Conv1d):
    def forward(self, audio):
        score = super().forward(audio)
        return [score], [[score]]


@pytest.fixture
def trainer():
    torch.manual_seed(42)
    branches = nn.ModuleDict(
        {key: PairedDiscriminatorAdapter(TinyBranch(1, 1, 1)) for key in ("mpd", "secondary")}
    )
    return GANTrainer(nn.Conv1d(1, 1, 1), branches, nn.Identity(), load_profile())


def test_separate_updates(trainer):
    x = torch.randn(2, 1, 128)
    g, d = trainer.generator, trainer.discriminators
    fake = g(x)
    g_before = g.weight.detach().clone()
    d_before = [p.detach().clone() for p in d.parameters()]
    trainer.update_discriminator(x, fake)
    assert all(p.grad is None for p in g.parameters())
    assert torch.equal(g_before, g.weight)
    assert all(not torch.equal(p, old) for p, old in zip(d.parameters(), d_before))
    d_after = [p.detach().clone() for p in d.parameters()]
    trainer.optimizer_d.zero_grad(set_to_none=True)
    trainer.config["mel_weight"] = 0  # Only the paths through D can update G.
    trainer.update_generator(x, fake)
    assert not torch.equal(g_before, g.weight)
    assert all(p.requires_grad and p.grad is None for p in d.parameters())
    assert all(torch.equal(p, old) for p, old in zip(d.parameters(), d_after))


def test_complete_steps(trainer):
    for step in (1, 2):
        metrics = trainer.train_step({"audio": torch.randn(1, 1, 128)})
        assert trainer.global_step == step
        assert all(torch.isfinite(v) and not v.requires_grad for v in metrics.values())
        torch.testing.assert_close(metrics["mel_weighted"], 45 * metrics["mel_reconstruction"])
        for opt in (trainer.optimizer_d, trainer.optimizer_g):
            assert all(state["step"] == step for state in opt.state.values())


def test_invalid_loss(trainer):
    with pytest.raises(FloatingPointError):
        trainer.train_step({"audio": torch.full((1, 1, 128), float("nan"))})
    assert trainer.global_step == 0
    assert not trainer.optimizer_d.state


def test_profiles():
    assert load_profile("cpu_overfit")["fixed_training_crop"]
    assert load_profile("gpu_train")["device"] == "cuda"
    with pytest.raises(ValueError):
        load_profile("typo")
