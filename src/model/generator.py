import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size, dilations):
        super().__init__()

        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()

        for d in dilations:
            self.convs1.append(
                weight_norm(
                    nn.Conv1d(
                        in_channels=channels,
                        out_channels=channels,
                        kernel_size=kernel_size,
                        dilation=d,
                        padding=(kernel_size * d - d) // 2,
                    )
                )
            )
            self.convs2.append(
                weight_norm(
                    nn.Conv1d(
                        in_channels=channels,
                        out_channels=channels,
                        kernel_size=kernel_size,
                        dilation=1,
                        padding=(kernel_size - 1) // 2,
                    )
                )
            )

    def forward(self, x):
        for c1, c2 in zip(self.convs1, self.convs2):
            residual = x
            x = F.leaky_relu(x, 0.1)
            x = c1(x)
            x = F.leaky_relu(x, 0.1)
            x = c2(x)
            x = x + residual

        return x


class Generator(nn.Module):
    def __init__(
        self,
        n_mels=80,
        hidden_dim=512,
        rates_u=(8, 8, 2, 2),
        k_u=(16, 16, 4, 4),
        k_r=(3, 7, 11),
        dilations=((1, 3, 5), (1, 3, 5), (1, 3, 5)),
    ):
        """
        rates_u = upsample rates, k_u = upsample kernels, k_r = resblock kernels
        """
        super().__init__()

        self.conv_pre = weight_norm(
            nn.Conv1d(
                in_channels=n_mels, out_channels=hidden_dim, kernel_size=7, padding=3
            )
        )
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()

        for i, (u, k) in enumerate(zip(rates_u, k_u)):
            in_ch = hidden_dim // (2**i)
            out_ch = hidden_dim // (2 ** (i + 1))
            self.ups.append(
                weight_norm(
                    nn.ConvTranspose1d(
                        in_channels=in_ch,
                        out_channels=out_ch,
                        kernel_size=k,
                        stride=u,
                        padding=(k - u) // 2,
                    )
                )
            )
            for kr, d in zip(k_r, dilations):
                self.resblocks.append(ResBlock(out_ch, kr, d))

        self.conv_post = weight_norm(
            nn.Conv1d(
                in_channels=hidden_dim // (2 ** len(rates_u)),
                out_channels=1,
                kernel_size=7,
                padding=3,
            )
        )

        self.num_kernels = len(k_r)

    def forward(self, mel):
        x = self.conv_pre(mel)
        for i in range(len(self.ups)):
            x = F.leaky_relu(x, negative_slope=0.1)
            x = self.ups[i](x)
            out = 0
            for j in range(self.num_kernels):
                out += self.resblocks[i * self.num_kernels + j](x)
            out /= self.num_kernels
            x = out
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        x = torch.tanh(x)
        return x
