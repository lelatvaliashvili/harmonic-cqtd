"""CPU and CUDA measurements for one mono waveform, excluding optimizer updates."""
from time import perf_counter
from statistics import median

import torch


@torch.no_grad()
def conv2d_flops(model, x):
    """Count multiply and add separately, excluding bias and non-Conv2d work."""
    total = 0

    def count(layer, inputs, output):
        nonlocal total
        total += 2 * output.numel() * layer.weight[0].numel()

    hooks = [m.register_forward_hook(count) for m in model.modules()
             if isinstance(m, torch.nn.Conv2d)]
    try:
        model(x)
    finally:
        for hook in hooks:
            hook.remove()
    return total


class _TransformConvolutions(torch.overrides.TorchFunctionMode):
    """Count functional convolutions inside resampling and nnAudio only."""
    def __init__(self):
        self.flops = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        if func in (torch.conv1d, torch.conv2d):
            weight = args[1] if len(args) > 1 else kwargs["weight"]
            self.flops += 2 * result.numel() * weight[0].numel()
        return result


@torch.no_grad()
def arithmetic(model, x):
    """One CQT branch forward. Representation counts are a partial estimate."""
    total = conv2d_flops(model, x)
    transform = _TransformConvolutions()
    alignment = mixer = 0
    for scale in model.discriminators:
        with transform:
            z = scale.compute_cqt(x)
        if hasattr(scale, "alignment"):
            # Each sampled coefficient gets a mask multiply. Linear interpolation
            # adds two multiplies and one addition. Exclude grid construction.
            elements = z.numel() * len(scale.alignment.ratios)
            alignment += elements * (4 if scale.alignment.mode == "fractional" else 1)
            # Bias-free 1x1 projection, same time and frequency dimensions.
            mixer += 2 * elements * scale.harmonic_mixer.out_channels
    return {
        "cnn_gflops": (total - mixer) / 1e9,
        "transform_conv_gflops": transform.flops / 1e9,
        "alignment_gflops": alignment / 1e9,
        "mixer_gflops": mixer / 1e9,
        "representation_partial_gflops": (transform.flops + alignment + mixer) / 1e9,
    }


@torch.no_grad()
def representation(model, x):
    for scale in model.discriminators:
        z = scale.compute_cqt(x)
        if hasattr(scale, "alignment"):
            aligned, _ = scale.alignment(z, scale.bins_per_octave)
            scale.harmonic_mixer(aligned.flatten(1, 2))
        else:
            z.permute(0, 3, 2, 1).contiguous()


def measure(model, x, warmup, repeats, *, paired_forward=None):
    def timestamp():
        if x.is_cuda:
            torch.cuda.synchronize(x.device)
        return perf_counter()

    times = {"representation_ms": [], "forward_ms": [], "backward_ms": []}
    if paired_forward is not None:
        times["discriminator_pair_ms"] = []
    for i in range(warmup + repeats):
        model.zero_grad(set_to_none=True)
        x.grad = None
        start = timestamp()
        representation(model, x)
        middle = timestamp()
        scores, features = model(x)
        end = timestamp()
        loss = sum(s.mean() for s in scores)
        before = timestamp()
        loss.backward()
        after = timestamp()
        if not torch.isfinite(loss) or not torch.isfinite(x.grad).all():
            raise ValueError("Non-finite score or waveform gradient")
        del scores, features, loss
        if i >= warmup:
            times["representation_ms"].append((middle-start) * 1000)
            times["forward_ms"].append((end-middle) * 1000)
            times["backward_ms"].append((after-before) * 1000)
        if paired_forward is not None:
            with torch.no_grad():
                start = timestamp()
                outputs = paired_forward()
                elapsed = timestamp() - start
                del outputs
            if i >= warmup:
                times["discriminator_pair_ms"].append(elapsed * 1000)
    return {key: median(values) for key, values in times.items()}, times
