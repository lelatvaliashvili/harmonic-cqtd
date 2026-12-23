# Harmonic CQT discriminator research

This branch contains the shared MS-SB-CQTD baseline, harmonic alignment methods,
audio data utilities, losses, evaluation tools and tests.

| Branch | Purpose |
| --- | --- |
| `main` | Shared components independent of the generator training loop |
| `initial-setup` | Reduced BigVGAN V2 CPU pilot, training and checkpoint evaluation |
| `experiment/hifigan-v2-harmonic-discriminator-bias` | Planned HiFi-GAN V2 experiments on harmonic alignment |

## HiFi-GAN V2 dependency and attribution

After cloning this branch on a workstation or GPU server, initialize the
official [HiFi-GAN repository](https://github.com/jik876/hifi-gan) at the
revision recorded by the parent repository.

```bash
git submodule update --init --recursive
git submodule status external/hifi-gan
```

The upstream [model definitions](external/hifi-gan/models.py) and
[V2 configuration](external/hifi-gan/config_v2.json) belong to the
[HiFi-GAN project by Kong, Kim and Bae](https://arxiv.org/abs/2010.05646).
The [MIT license](external/hifi-gan/LICENSE) credits Jungil Kong (2020).
The submodule provides source code. Training and pretrained weights are separate.

Keep the upstream checkout unchanged. In local integration code, identify
the upstream classes being called. For any code copied or adapted outside
`external/`, place a comment immediately above the reused block identifying
the original author, a commit-specific link to the source file and lines,
and what was changed. Preserve the upstream copyright and license notice
with redistributed copies or substantial portions. Cite the paper and
implementation when reporting experiments.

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
