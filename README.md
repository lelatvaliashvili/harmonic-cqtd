# Harmonic CQT discriminator research

This branch contains the shared MS-SB-CQTD baseline, harmonic alignment methods,
audio data utilities, losses, evaluation tools and tests.

| Branch | Purpose |
| --- | --- |
| `main` | Shared components independent of the generator training loop |
| `initial-setup` | Reduced BigVGAN V2 CPU pilot, training and checkpoint evaluation |
| `experiment/hifigan-v2-harmonic-discriminator-bias` | Planned HiFi-GAN V2 experiments on harmonic alignment |

## Run the shared tests

From the repository root in an activated Python environment, run

```bash
python -m pip install -e '.[test,pilot,evaluation]'
python -m pytest -q
```

The tests use synthetic inputs and do not require a BigVGAN checkout.
For audio benchmarks, pass your own CSV to `scripts/benchmark_audio.py --manifest`.
The example manifest references optional audio files from the BigVGAN checkout.

## Explore the implementation

- [CQT discriminator](src/harmonic_codec/discriminators/ms_sb_cqtd.py)
- [Harmonic discriminator](src/harmonic_codec/discriminators/harmonic_cqtd.py)
- [Rounded and fractional alignment](src/harmonic_codec/representations/harmonic_stack.py)
- [Representation configurations](configs/models/representations/)
