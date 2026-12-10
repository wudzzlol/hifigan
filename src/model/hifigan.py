from torch import nn


class HiFiGAN(nn.Module):
    def __init__(self, generator, discriminator):
        super().__init__()

        self.generator = generator
        self.discriminator = discriminator

    def forward(self, mel, **kwargs):
        return {"audio_fake": self.generator(mel)}
