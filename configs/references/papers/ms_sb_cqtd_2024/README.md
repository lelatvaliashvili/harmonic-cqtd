# MS-SB-CQTD paper reference

These YAML files transcribe the experimental protocol reported by Gu et al.,
*Multi-Scale Sub-Band Constant-Q Transform Discriminator for High-Fidelity
Vocoder* (ICASSP 2024; arXiv:2311.14957v1).

They are reference records, not executable experiment configurations. Values
that the paper does not report are `null`; they must not be guessed.

The paper prose and the released Amphion/BigVGAN implementations are not
identical in every architectural detail. In particular:

- the paper reports 32 channels and a `(3, 8)` first sub-discriminator
  convolution;
- the released Amphion implementation defines `(3, 9)` as the shared kernel
  for its first and dilated convolutional layers;
- the paper reports one global CQT hop length of 256;
- the current project baseline uses the BigVGAN-style multiscale hops
  `[512, 256, 256]` and 128 filters.

Therefore, `configs/models/discriminators/ms_sb_cqtd.yaml` must remain separate
from these files. A thesis experiment should identify itself as either a paper
reproduction, a released-code reproduction, or an explicitly documented
adaptation.

Source consulted: https://arxiv.org/abs/2311.14957, version 1, Sections 2 and
3.1. Before final experiments, also pin the exact source-code commit used.
