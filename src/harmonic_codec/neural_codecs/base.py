"""Minimal interface that keeps codec experiments architecture-agnostic."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch import nn


@dataclass
class CodecOutput:
    reconstructed_audio: torch.Tensor
    codes: torch.Tensor | None = None
    commitment_loss: torch.Tensor | None = None


class NeuralCodec(nn.Module, ABC):
    @abstractmethod
    def forward(self, audio: torch.Tensor) -> CodecOutput:
        """Encode, quantize and decode a waveform batch."""

