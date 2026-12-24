# Evaluating experiments A–E

The [design](EXPERIMENT_DESIGN.md) compares separately trained HiFi-GAN V2 generators.
For each reference crop, the generator reconstructs audio from its mel spectrogram.
The [evaluator](src/harmonic_cqtd/evaluation/evaluator.py) compares the reconstruction with the reference waveform.
Discriminator losses are training diagnostics.

## 1. Select checkpoints before looking at test results

[GANTrainer.validate](src/harmonic_cqtd/training/trainer.py#L136) measures full-band
HiFi-GAN mel L1 on fixed validation crops. It averages clips within each category,
then gives each category equal weight. TensorBoard records the category scores
and their macro average under `validation/mel_l1`, along with example previews.

Use **best.pt** for the lowest validation macro error or **final.pt** for the
same completed update budget. Choose one rule across A–E. Validation-selected
steps may differ. Reserve test data for the comparison after development.

## 2. Score the same crops

These commands require prepared manifests and trained checkpoints. Use the same
`ROOT` (audio directory), `MANIFESTS` (CSV directory) and recorded `ID`
(SHA-256 of experiment.json) as training. The [dataset config](configs/data/dataset.yaml)
sets five-second evaluation crops (110,250 mono samples at 22,050 Hz).

These commands should run after five trained runs named A-1234 through E-1234.
Run from the repository root in the project environment. Set the device to
`cuda` on a GPU server. To score one run, use just its letter in the loop.

```bash
for variant in A B C D E; do
  python scripts/run_experiment.py --root "$ROOT" --manifests "$MANIFESTS" \
    --expected "$ID" --run "runs/$variant-1234" evaluate \
    --split test --checkpoint best.pt --device cpu --examples 1 || break
done
```

Test covers M4Singer singing, LibriTTS speech and MUSDB bass and other stems.
Use `--split generalization` for vocals, drums and mixtures from the same MUSDB test partition. Report these scores separately because tracks can overlap with the main test set.

## 3. Read the scores

[Waveform and spectral metrics](src/harmonic_cqtd/evaluation/spectral.py)
and [mel, speech and pitch metrics](src/harmonic_cqtd/evaluation/pairs.py)
are computed per clip.

| Metric | Applies to | Interpretation |
| --- | --- | --- |
| si_sdr_db | All | Higher means less residual waveform error after gain matching. |
| mr_stft | All | Lower relative magnitude and log-magnitude error across FFT sizes 512, 1024 and 2048. |
| lsd_db | All | Lower RMS log-spectral distance in dB. |
| phase_rad | All | Lower wrapped phase error in bins with energy in both signals. |
| mel_l1 | All | Lower mean absolute difference between 80-band log-mel spectra. This librosa transform differs from validation, so compare scores within each stage. |
| estoi | Speech | Higher estimated speech intelligibility. Clips with insufficient active speech can lack a score. |
| f0_rmse_hz | Singing and speech | Lower pYIN pitch error on frames voiced in both signals. |
| voiced_pairs | Singing and speech | Count of jointly voiced frames. Use it to interpret pitch coverage. |
| voicing_error | Singing and speech | Lower fraction of frames where voicing decisions disagree. |

pYIN estimates pitch for monophonic singing and speech. F0 RMSE should be reported alongside
voicing error and the count of jointly voiced frames. These metrics do not measure individual harmonic levels.

## 4. Compare paired results

The runner writes to the directory passed to `--run`. With `--run runs/D-1234`,
training records validation scores in `metrics.jsonl` and `tensorboard/` under
that directory. Run the separate `evaluate` command in Section 2 to create
the following files under `runs/D-1234/evaluation/`.

| Path | Contents |
| --- | --- |
| `test-best.pt-<step>.json` | Checkpoint step, settings, category means and valid counts |
| `test-best.pt-<step>.jsonl` | Clip IDs, crop starts in source samples, categories and individual scores |
| `listening/test-best.pt-<step>/` | Reference and reconstructed WAV pairs per category, controlled by `--examples` |

Keep each JSON and JSONL together. Repeating the same split, checkpoint name
and step overwrites matching files. The command below creates a separate
comparison CSV at `runs/test-1234.csv`.

```bash
python scripts/compare_runs.py runs/{A,B,C,D,E}-1234/evaluation/test-best.pt-*.json \
  --out runs/test-1234.csv
```

If several steps match, pass exact report paths. Choose a fresh CSV filename.
The [comparison code](src/harmonic_cqtd/evaluation/compare.py) checks shared
settings, dataset ID, seed, split, checkpoint rule and crop identities.
For each metric, the CSV uses clips with valid values across every selected run.
Check `paired` against `total` before comparing means. Repeat separately per seed
and split. The CSV does not estimate uncertainty across training seeds.

## 5. Optional checks

For local pilot audio, run `python scripts/prepare_categories.py --out data/manifests/smoke_test`
then `python scripts/check_evaluation.py --out runs/evaluation_check/my_lowpass`.
This exercises the metrics with a low-pass comparison.

[Evaluate pairs](scripts/evaluate_pairs.py) supports separate listening pilots
and ratings. The checkpoint examples alone cannot establish listener preference.
Keep listener mappings and audio private. Back up the ignored run directories
outside Git, including checkpoints, manifests and raw reports.

## 6. Computational cost

**Full training updates for A–E.** At each logging interval, inspect
`performance` in the run’s `metrics.jsonl` or TensorBoard. The
[trainer](src/harmonic_cqtd/training/trainer.py#L203-L212) times both optimizer
updates together. Data loading, validation and checkpoint writes fall outside
that timer. Report median `step_seconds` and `examples_per_second` after warm-up.
On CUDA, `gpu_memory_mib` measures peak PyTorch allocation during the step.
On macOS and Linux CPU runs, `process_peak_rss_mib` is the process lifetime peak.

**Standalone CPU benchmark for A–D.** Use a fresh output directory.

```bash
python scripts/benchmark_discriminators.py --samples 8192 --warmup 2 --repeats 5 --out runs/cqt-cpu-8192
```

[GFLOP estimates](src/harmonic_cqtd/evaluation/complexity.py) count a multiply
and an addition as two operations. For one forward pass, add `cnn_gflops` and
`representation_partial_gflops` for a partial estimate. The latter includes
transform convolutions, alignment and the mixer. Adding `conv2d_gflops`
again would double-count work. These estimates omit some operations, memory
traffic, the generator, MPD, MSD, backward passes and optimizer updates.

