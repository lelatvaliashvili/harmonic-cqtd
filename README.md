# Harmonic CQT discriminators

This project investigates whether harmonic alignment in a CQT discriminator
improves audio reconstruction with HiFi-GAN V2. Experiments A–E keep the
generator, multi-period discriminator (MPD) and multi-scale discriminator
(MSD) architectures fixed and vary the CQT representation.


See the [experimental design](EXPERIMENT_DESIGN.md) and [evaluation plan](EVALUATION.md).

## Run a model check

From the repository root in an activated Python environment, run

```bash
git submodule update --init --recursive
python -m pip install -e '.[evaluation]'
python scripts/check_hifigan.py A
```

The submodule provides the official HiFi-GAN code. The install command includes
audio and plotting libraries used by the model check.

[check_hifigan.py](scripts/check_hifigan.py) initializes the generator and all
three discriminator branches with fresh weights. It creates 8,192 samples of
random noise, converts them to a mel spectrogram and reconstructs a waveform.
It checks the output shape, losses and gradient flow back to the generator.
No dataset or checkpoint is required. The check performs no training updates.

A successful run prints `A 22050 Hz (1, 1, 8192)` and one line each for
`mpd`, `msd` and `spectral`. To check fractional harmonic alignment instead
of the plain CQT baseline, run

```bash
python scripts/check_hifigan.py D
```

## Inference on a new recording

This step requires a trained generator checkpoint. Once one is available,
replace the example paths with your checkpoint and input WAV file.

```bash
python scripts/infer.py --checkpoint path/to/generator.pt --input example.wav --output reconstruction.wav
```

## Attribution

The pinned [HiFi-GAN submodule](https://github.com/jik876/hifi-gan) supplies
the V2 configuration and model definitions by [Kong, Kim and Bae](https://arxiv.org/abs/2010.05646)
under the [MIT license](external/hifi-gan/LICENSE). The spectral baseline
follows [Gu et al., ICASSP 2024](https://arxiv.org/abs/2311.14957).
