"""Reproducible, RMS-matched harmonic probes at 24 kHz."""
import torch


def probes(seed=1234):
    rng = torch.Generator().manual_seed(seed)
    t = torch.arange(24000, dtype=torch.float64) / 24000
    h = torch.arange(1, 9, dtype=torch.float64)[:, None]

    def tone(cents=0, random_phase=False, keep=1):
        frequencies = 220 * h
        frequencies[2] *= 2 ** (cents / 1200)
        phase = torch.rand(8, 1, generator=rng) if random_phase else 0
        return (keep * (2 * torch.pi * (frequencies*t + phase)).sin() / h).sum(0)

    clean = tone()
    noise = torch.randn(t.shape, generator=rng)
    cases = {"reference": clean, "h3_20c": tone(20), "h3_50c": tone(50),
             "no_h1": tone(keep=h > 1), "even_only": tone(keep=h % 2 == 0),
             "random_phase": tone(random_phase=True),
             "noise_20db": clean + 0.1 * clean.norm() * noise / noise.norm()}
    return {k: (v * (0.15 / v.square().mean().sqrt())).float() for k, v in cases.items()}
