import math

import torch


def si_sdr(x, y):
    """Zero-mean SI-SDR in dB with a finite +/-120 dB reporting range."""
    x, y = x - x.mean(), y - y.mean()
    if x.norm() == 0:
        raise ValueError("SI-SDR needs a nonconstant reference")
    if y.norm() == 0:
        return -120.0
    # Compare projected reference energy to residual energy after gain matching.
    target = x * (x.dot(y) / x.dot(x))
    ratio = target.norm() / (y - target).norm().clamp_min(1e-30)
    return float(20 * ratio.clamp(1e-6, 1e6).log10())


@torch.no_grad()
def objective_metrics(reference, estimate):
    x, y = [torch.as_tensor(v, dtype=torch.float64) for v in (reference, estimate)]
    if x.ndim != 1 or x.shape != y.shape or x.numel() < 2048:
        raise ValueError("Expected aligned mono signals of equal length >= 2048 samples")
    pair = torch.stack([x, y])
    if not torch.isfinite(pair).all():
        raise ValueError("Non-finite audio")
    results = {"si_sdr_db": si_sdr(x, y)}
    spectral, distances, phases = [], [], []

    for size in (512, 1024, 2048):
        window = torch.hann_window(size, dtype=x.dtype, device=x.device)
        a, b = torch.stft(pair, size, size//4, window=window, return_complex=True)
        mag, pred = a.abs(), b.abs()
        diff = mag.clamp_min(1e-7).log() - pred.clamp_min(1e-7).log()
        # MR-STFT combines relative magnitude error and log-magnitude L1 at three resolutions.
        spectral.append((mag-pred).norm()/mag.norm() + diff.abs().mean())
        # LSD averages per-frame RMS log-magnitude differences in decibels.
        distances.append(diff.square().mean(dim=0).sqrt().mean() * 20/math.log(10))

        valid = torch.minimum(mag, pred) > mag.max() * 1e-3
        if valid.any():
            # Wrap phase differences onto the circle for bins energetic in both signals.
            delta = torch.angle(a[valid]) - torch.angle(b[valid])
            phases.append(torch.atan2(delta.sin(), delta.cos()).abs().mean())
    results["mr_stft"] = float(torch.stack(spectral).mean())
    results["lsd_db"] = float(torch.stack(distances).mean())
    results["phase_rad"] = float(torch.stack(phases).mean()) if phases else None
    return results
