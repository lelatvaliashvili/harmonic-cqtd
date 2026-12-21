import pytest
import torch

from harmonic_codec.losses import (
    discriminator_lsgan_loss,
    feature_matching_loss,
    generator_lsgan_loss,
)


def test_lsgan_losses_have_expected_values_and_gradients():
    real = [torch.tensor([0.5, 2.0], requires_grad=True)]
    fake = [torch.tensor([-0.5, 0.0], requires_grad=True)]
    discriminator_loss = discriminator_lsgan_loss(real, fake)
    torch.testing.assert_close(discriminator_loss, torch.tensor(0.75))
    discriminator_loss.backward()
    assert real[0].grad is not None
    assert fake[0].grad is not None

    generator_scores = [torch.tensor([-0.25], requires_grad=True)]
    generator_loss = generator_lsgan_loss(generator_scores)
    torch.testing.assert_close(generator_loss, torch.tensor(1.5625))
    generator_loss.backward()
    assert generator_scores[0].grad is not None


def test_feature_matching_uses_bigvgan_scaling():
    real = [[torch.randn(2, 3, requires_grad=True)]]
    fake = [[torch.randn(2, 3, requires_grad=True)]]
    loss = feature_matching_loss(real, fake)
    torch.testing.assert_close(loss, 2 * (real[0][0] - fake[0][0]).abs().mean())
    loss.backward()
    assert real[0][0].grad is not None
    assert fake[0][0].grad is not None


@pytest.mark.parametrize(
    "call",
    [
        lambda: discriminator_lsgan_loss([], []),
        lambda: generator_lsgan_loss([]),
        lambda: feature_matching_loss([], []),
    ],
)
def test_losses_reject_empty_inputs(call):
    with pytest.raises(ValueError):
        call()
