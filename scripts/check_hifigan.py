"""Check one full HiFi-GAN configuration with synthetic audio and no optimizer updates."""

import argparse
import torch

from harmonic_cqtd.training.factory import build_models, load_experiment
from harmonic_cqtd.losses import (
    discriminator_lsgan_loss,
    generator_lsgan_loss,
    feature_matching_loss,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=list("ABCDE"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = load_experiment(args.variant)
    generator, branches = build_models(config, args.device)
    rng = torch.Generator().manual_seed(config["seed"])
    real = torch.randn(1, 1, generator.h.segment_size, generator=rng).to(args.device) * 0.1
    fake = generator(real)
    assert fake.shape == real.shape
    print(args.variant, config["sampling_rate"], "Hz", tuple(fake.shape))
    for name, branch in branches.items():
        # Leave MSD in train mode to initialize its spectral normalization estimates.
        branch.requires_grad_(False)
        r, f, rm, fm = branch(real, fake)
        d = discriminator_lsgan_loss(r, f)
        g = generator_lsgan_loss(f) + feature_matching_loss(rm, fm)
        grad = torch.autograd.grad(
            g, generator.generator.conv_post.weight_v, retain_graph=name != list(branches)[-1]
        )[0]
        if not (torch.isfinite(d) and torch.isfinite(g) and 0 < grad.norm() < float("inf")):
            raise RuntimeError(f"Invalid losses or generator gradient in {name}")
        print(
            name,
            len(f),
            "outputs | D",
            d.item(),
            "| G adversarial + FM",
            g.item(),
            "| generator gradient norm",
            grad.norm().item(),
        )


if __name__ == "__main__":
    main()
