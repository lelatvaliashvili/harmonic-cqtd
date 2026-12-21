# Introducing Harmonic Inductive Bias into CQT-Based Discriminators for Neural Vocoders 

This project tests whether aligning harmonically related frequencies helps a GAN
discriminator detect audio artifacts and improve reconstruction quality.

The current pilot uses a reduced BigVGAN vocoder to reconstruct waveforms from
mel spectrograms. The baseline and fractional variants share the generator,
multi-period discriminator, preprocessing and training recipe. The spectral
discriminator is the experimental variable. The goal is a controlled comparison
within a small GAN compute budget. Results apply to the tested vocoder only.
Codec bitrate and listening quality remain open questions.

## Research question

Can an explicit harmonic representation—octave stacking, integer-harmonic
stacking, canonical HCQT, or a learned harmonic front end—make a discriminator
more sensitive to structured audio-codec artifacts than a parameter-matched
MS-SB-CQTD baseline, and does that sensitivity improve perceived reconstruction
quality?

## Layout

```text
harmonic-cqtd/
├── archive/legacy/
├── configs/
│   ├── data/
│   ├── models/{vocoders,neural_codecs,discriminators,representations}/
│   ├── references/papers/
│   ├── training/
│   └── experiments/
├── requirements/
├── notebooks/
├── pyproject.toml
├── scripts/
├── src/harmonic_codec/
│   ├── data/
│   ├── discriminators/
│   ├── evaluation/
│   ├── neural_codecs/
│   ├── representations/
│   ├── training/
│   ├── vocoders/
│   └── losses.py
└── tests/
```

Local data, run outputs, research notes and exploratory notebooks in
`data/`, `runs/`, `docs/`, `notebooks/archive/` and `notebooks/background/` are ignored by Git.

## Local setup

From the repository root, create the environment and install the test dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
```

In a new shell, run `source .venv/bin/activate` from the repository root.

## Configuration principle

An experiment selects one item from every independent axis:

```text
experiment = data + codec + representation + discriminator + training
```

## Implemented versus planned

Implemented:

- octave alignment for ratios `1, 2, 4, 8`
- rounded and fractional integer-harmonic alignment
- canonical Bittner-style multi-CQT HCQT for ratios `0.5, 1, 2, 3, 4, 5`
- validity masks and gradient tests
- a minimal codec interface
- packaged MS-SB-CQTD baseline with validated configuration
- shared least-squares adversarial and BigVGAN-style feature-matching losses
- baseline shape, signal, gradient, migration-regression, and GAN smoke tests
- harmonic discriminator with octave, rounded and fractional single-CQT alignment
- identity initialization, gradient and optimizer checks for all three modes
- reduced BigVGAN training, checkpoint resume and TensorBoard logging
- paired objective metrics, synthetic harmonic corruption probes and compute benchmarks

Planned:

- EnCodec-like adapter
- parameter-matched discriminator experiments
- end-to-end adversarial codec training

## Harmonic discriminator

Use the same baseline weights for each comparison. Initialize before training,
and skip initialization when resuming a trained harmonic checkpoint.

```python
from harmonic_codec.discriminators import (
    MultiScaleHarmonicCQTD, MultiScaleSubbandCQTDiscriminator,
)
from harmonic_codec.representations import build_alignment

baseline = MultiScaleSubbandCQTDiscriminator()
representation_config = {"alignment": "fractional", "ratios": list(range(1, 9))}
model = MultiScaleHarmonicCQTD(baseline.config, representation_config=representation_config)
model.initialize_from_baseline(baseline)
alignment = build_alignment(representation_config)
# aligned, mask = alignment(cqt, bins_per_octave=24)
# scores, feature_maps = model(audio)
```

The factory also accepts `"octave"`, `"rounded"`, `"fractional"` or a loaded
representation YAML mapping. For complex CQT input [B,F,T,2], alignment returns
[B,H,2,T,F] and a grid validity mask [H,F]. Invalid positions are zeroed.
Each scale projects 2H channels to two with a bias-free 1×1 convolution before
octave splitting. Ratio 1 is required for the initial pass-through. Canonical
HCQT uses a separate waveform-based transform.

The tests compare local models at initialization and exercise tiny adversarial
updates. Reconstruction quality requires separate evaluation after training.

## Evaluation metrics

Run `scripts/evaluate.py` to compare paired reference and reconstructed WAV files.
Run `scripts/benchmark_checkpoint.py` to reconstruct the validation or test split.

| Metric | What it measures | Applied to | Direction |
|---|---|---|---|
| SI-SDR (dB) | Waveform reconstruction fidelity after scale alignment | Speech and music | Higher is better |
| MR-STFT | Spectral convergence and log-magnitude error over 512, 1024, and 2048 point STFTs | Speech and music | Lower is better |
| LSD (dB) | Log-spectral distance | Speech and music | Lower is better |
| Phase error (radians) | Mean circular phase difference over STFT bins | Speech and music | Lower is better |
| ESTOI | Extended short-time objective intelligibility | Speech only | Higher is better |
| UTMOS | Pretrained model prediction of perceived speech quality | Speech only, optional | Higher is better |
| Generator RTF | Synthesis time divided by audio duration | Speech and music | Lower is faster |

Checkpoint evaluation also reports targeted synthetic harmonic probes, including
detuned, missing, even-only, phase-randomized, noisy, and inharmonic partials.
These measure discriminator score changes and harmonic peak or energy errors.
They are diagnostic results, separate from reconstructed-audio quality metrics.

The benchmark records trainable parameters, CNN and representation GFLOPs, and
representation, discriminator forward, paired-discriminator, and backward latency.
GFLOPs are arithmetic estimates. Representation GFLOPs are partial because some
transform and indexing operations are not counted.

UTMOS is optional and requires downloading/loading the pretrained SpeechMOS model.
ViSQOL and SIGMOS are not implemented. Current metric support does not imply that
the baseline and harmonic models have been trained and compared. The 30-recording
pilot split is for pipeline verification, not thesis-level statistical claims.

## Scientific workflow

1. Unit-test mappings, masks, shapes, and gradients.
2. Validate representations using controlled synthetic signals.
3. Test clean-versus-corrupted ranking before expensive GAN training.
4. Reproduce the unchanged baseline.
5. Run parameter- and compute-aware discriminator ablations.
6. Integrate the strongest candidate into one codec.
7. Report objective, targeted harmonic, and perceptual results separately.

## Validation

Run these checks from the repository root with the virtual environment active.

```bash
python scripts/validate_ms_sb_cqtd.py
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Pilot integration tests use temporary synthetic WAVs and can be skipped if the
optional dependencies or upstream checkout are missing. After the setup below,
run `python -m pytest -q -rs tests/test_mixed_pilot.py` to check for skips.

## CPU pilot

### Install the pilot dependencies

With the virtual environment active, install the extras and clone the pinned
BigVGAN revision into a fresh directory. If you already have the checkout,
verify its commit with `git -C external/BigVGAN rev-parse HEAD`.

```bash
python -m pip install -e '.[test,pilot]'
git clone https://github.com/NVIDIA/BigVGAN.git external/BigVGAN
git -C external/BigVGAN checkout --detach 7d2b454564a6c7d014227f635b7423881f14bdac
```

On Apple Silicon with Python 3.13, add `-c requirements/macos-arm64-py313.txt`
to the install command to use the tested dependency versions.

### Prepare mini30

Start with an empty `data/raw/` and keep excerpts and cache files local.
Run these commands in order for a new dataset. If mini30 is already prepared,
run only the final verification command.

```bash
python scripts/fetch_smoke.py speech
python scripts/fetch_smoke.py music
python scripts/verify_mini30.py
python scripts/prepare_dataset.py --profile mini30
python scripts/verify_mini30.py
```

The first verification checks the excerpts against `configs/data/mini30_sources.csv`.
The second also checks the split manifests. The subset contains 30 short speech
and music excerpts. Each speech split has one speaker, and some music splits
share an artist. Use it to verify the pipeline before scaling up.

### Train, resume and evaluate

Use fresh output directories. Run two steps per variant to check the pipeline.

```bash
for variant in baseline fractional; do
  python scripts/train.py --config "configs/experiments/mini30_${variant}.yaml" \
    --out "runs/mini30/${variant}-2" --until 2
done
```

Resume each variant from its own checkpoint to the configured step limit.
The checkpoint includes model, optimizer and scheduler state.

```bash
for variant in baseline fractional; do
  python scripts/train.py --config "configs/experiments/mini30_${variant}.yaml" \
    --resume "runs/mini30/${variant}-2/step_2.pt" --out "runs/mini30/${variant}-resumed"
done
```

To verify paired evaluation on the two-step checkpoints, run the following
commands. For a longer comparison, use the same checkpoint step for both
variants and new output directories. Validation is the default split.
Reserve `--split test` for the final comparison.

```bash
for variant in baseline fractional; do
  python scripts/benchmark_checkpoint.py --config "configs/experiments/mini30_${variant}.yaml" \
    --checkpoint "runs/mini30/${variant}-2/step_2.pt" --out "runs/mini30/${variant}-validation-2"
done
```

### View TensorBoard

From the repository root with the virtual environment active, run

```bash
tensorboard --logdir runs --port 6006
```

Open [localhost:6006](http://localhost:6006). Use `--logdir runs/mini30` to
limit the view to the pilot above. Each training directory contains a
`tensorboard/` subdirectory. Stop the server with Ctrl+C.
