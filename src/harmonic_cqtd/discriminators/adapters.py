"""
standardize discriminator interfaces
"""

from torch import nn


class PairedDiscriminatorAdapter(nn.Module):

    def __init__(self, discriminator):
        super().__init__()

        self.discriminator = discriminator

    def forward(self, real, fake):
        real_scores, real_maps = self.discriminator(real)
        fake_scores, fake_maps = self.discriminator(fake)

        return (
            real_scores,
            fake_scores,
            real_maps,
            fake_maps,
        )
