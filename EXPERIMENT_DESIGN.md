# Harmonic alignment in CQT discriminators

**Research question.** Can explicit harmonic alignment improve a vocoder discriminator’s sensitivity to harmonic artifacts and the quality of reconstructed audio at a small additional training cost?

The [experiment configuration](configs/experiments/hifigan_v2.yaml#L9-L14) defines runs A–E.

This is an experimental proposal. No ranking of the systems is assumed. Class and function names are included so the references remain searchable as lines move.

## 1. The Baseline

The baseline of this research is Multi-Scale Sub-Band Constant-Q-Transform discriminator.

[Gu et al., ICASSP 2024](https://arxiv.org/pdf/2311.14957) add CQT discrimination to HiFi-GAN. We follow that combination with V2 and our local CQT settings.

The [shared architecture](configs/models/discriminators/ms_sb_cqtd.yaml) has three scales.
Each covers nine octaves. The (bins per octave, hop in samples) pairs are
(24, 512), (36, 256) and (48, 256). The [factory](src/harmonic_cqtd/training/factory.py#L38-L42)
overrides the standalone 24 kHz setting with the V2 waveform rate of 22,050 Hz.
The CQT branch upsamples internally before filtering.

## 2. Run matrix

Generator if fixed: HiFi-GAN V2

| Run | Discriminators | Change under study |
| --- | --- | --- |
| [A](configs/models/representations/plain_cqt.yaml) | MPD + MSD + MS-SB-CQTD | Plain complex CQT |
| [B](configs/models/representations/octave_stack.yaml) | MPD + MSD + modified MS-SB-CQTD | Octave-only harmonic stacking using powers-of-two frequency ratios (1, 2, 4, 8) |
| [C](configs/models/representations/rounded_stack.yaml) | MPD + MSD + modified MS-SB-CQTD | Ratios 1–8, nearest-bin shifts, learned projection |
| [D](configs/models/representations/harmonic_stack.yaml) | MPD + MSD + modified MS-SB-CQTD | Same ratios and layers as C, fractional shifts |
| [E](configs/models/representations/direct_hcqt.yaml) | MPD + MSD + modified MS-SB-CQTD | Direct complex coefficients at ratios 1–8 |

B, C, D and E modify the input stage inside each CQT scale.
There is always only one of the above spectral discriminators per system.

| Comparison | What can be learned | Interpretation limit |
| --- | --- | --- |
| A vs C or D | Effect of adding the complete alignment module | Includes the mixer and access to distant bins |
| C vs D | Effect of nearest-bin versus linear sampling | Includes any change in boundary validity and phase cancellation |
| A vs E vs D | Compare direct filter banks with interpolation and plain CQT | Measure compute and memory too |
| D vs B | Whether extending octave-only context to eight harmonics helps | B also has fewer channels and weights |

### Direct HCQT comparison

E adapts Bittner’s independent filter banks to the same eight ratios, complex channels and valid bin positions as D. 



## 3. Rounded and fractional alignment

Let K be bins per octave, h the frequency ratio, k the starting bin and t the frame. Since one octave doubles frequency, the desired shift in bins is

$$
\Delta_h = K\log_2(h).
$$

See [harmonic_offsets, lines 13–20](src/harmonic_cqtd/representations/harmonic_stack.py#L13-L20). At the scale’s resolution of 24 bins per octave the shifts are as follows.

| Ratio | Shift in bins | Nearest bin |
| ---: | ---: | ---: |
| 1 | 0.000 | 0 |
| 2 | 24.000 | 24 |
| 3 | 38.039 | 38 |
| 4 | 48.000 | 48 |
| 5 | 55.726 | 56 |
| 6 | 62.039 | 62 |
| 7 | 67.377 | 67 |
| 8 | 72.000 | 72 |

**C uses the nearest bin.** [rounded_harmonic_gather, lines 50–68](src/harmonic_cqtd/representations/harmonic_stack.py#L50-L68) implements

$$
X_h(k,t)=X(k+\operatorname{round}(\Delta_h),t).
$$

**D uses both bins, giving more weight to the closer one.** The fraction
comes from the shift in CQT bins, even when the harmonic ratio is a whole number.

For example, start at bin 10 at time frame $t$. At 24 bins per octave, the
fifth harmonic has a shift of $24\log_2(5) \approx 55.726$ bins. Its target
position is $10 + 55.726 = 65.726$.

- C picks bin 66, the nearest bin.
- D goes 72.6% of the way from bin 65 to bin 66. It uses 27.4% of the value
  at bin 65 and 72.6% of the value at bin 66.

$X(k,t)$ means the complex CQT value stored at frequency bin $k$ in time frame
$t$. Both lookups use the same frame. If the real parts at bins 65 and 66
are 2 and 6, the rounded weights give $0.274(2)+0.726(6)=4.904$. Using the
full shift, the implementation returns about 4.905 for the real part. It repeats that calculation with the imaginary parts.

Interpolation acts on real and imaginary components. Opposing phases can cancel, so a more precise target coordinate does not guarantee a more accurate coefficient. Both samplers zero invalid positions and return a validity mask. The current forward pass discards the mask. Inspect the valid fraction by ratio so boundary effects are visible.

### Parameter cost and initialization

[flatten_harmonic_channels, lines 71–76](src/harmonic_cqtd/representations/harmonic_stack.py#L71-L76) maps a tensor of shape `[batch, H, 2, time, frequency]` to `[batch, 2H, time, frequency]`. The two components are real and imaginary.

[HarmonicDiscriminatorCQT.__init__ and reset_mixer, lines 23–44](src/harmonic_cqtd/discriminators/harmonic_cqtd.py#L23-L44) create a bias-free 1×1 convolution and initially pass through only ratio 1. With H = 8, the layer adds 16 × 2 = **32 weights per scale**, or 96 for three scales. B adds 16 per scale. 

## 5. Data for experiments A–E

All five runs use the same [dataset configuration](configs/data/dataset.yaml)
and split manifests. Seed 1234 fixes the singer and track assignments.

| Source | Train (h) | Validation (h) | Test (h) | Split rule |
| --- | ---: | ---: | ---: | --- |
| M4Singer singing | 18 | 1 | 1 | Reserve two singers for validation and two others for testing. Train on the remaining singers. |
| LibriTTS speech | 20 | 1 | 1 | Use `train-clean-100`, `dev-clean` and `test-clean`, respectively, with disjoint speakers. |
| MUSDB18-HQ bass and other stems | 5 | 0.5 | 0.5 | Reserve 15 training tracks for validation. Use the official test tracks for testing. |
| **Total** | **43** | **2.5** | **2.5** | **48 hours of source recordings targeted** |

These are approximate caps on recording duration. After filtering, check
`experiment.json` under `statistics` for actual hours and shortfalls.

## 6. Training and evaluation protocol

The [evaluation guide](EVALUATION.md) lists implemented metrics, report paths and commands.
Compare quality alongside [training cost and GFLOPs](EVALUATION.md#6-computational-cost).
The checkpoint runner measures reconstruction. Controlled discriminator probes,
formal listening tests and statistical analysis across seeds are separate research tasks.


