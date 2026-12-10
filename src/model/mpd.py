import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()

        self.period = period
        self.convs = nn.ModuleList()
        channels = ((1, 32), (32, 128), (128, 512), (512, 1024), (1024, 1024))

        for i, (c_in, c_out) in enumerate(channels):
            stride = (3, 1) if i < len(channels) - 1 else 1
            self.convs.append(
                weight_norm(
                    nn.Conv2d(
                        in_channels=c_in,
                        out_channels=c_out,
                        kernel_size=(5, 1),
                        stride=stride,
                        padding=(2, 0),
                    )
                )
            )

        self.conv_post = weight_norm(
            nn.Conv2d(
                in_channels=1024,
                out_channels=1,
                kernel_size=(3, 1),
                stride=1,
                padding=(1, 0),
            )
        )

    def forward(self, x):
        T = x.shape[-1]
        if T % self.period != 0:
            x = F.pad(x, (0, self.period - T % self.period), mode="reflect")
            T = x.shape[-1]

        x = x.reshape(x.shape[0], 1, T // self.period, self.period)
        fmap = []

        for c in self.convs:
            x = c(x)
            x = F.leaky_relu(x, negative_slope=0.1)
            fmap.append(x)

        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)
        return x, fmap


class MPD(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7, 11)):
        super().__init__()

        self.discriminators = nn.ModuleList(PeriodDiscriminator(p) for p in periods)

    def forward(self, x):
        scores = []
        fmaps = []
        for disc in self.discriminators:
            score, fmap = disc(x)
            scores.append(score)
            fmaps.append(fmap)
        return scores, fmaps
