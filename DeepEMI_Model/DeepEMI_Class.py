import torch
import torch.nn as nn
import torch.nn.functional as F
from math import sqrt


class SpectralGateBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()

        # One real-valued gain per channel and frequency bin.
        # Both real and imaginary FFT components contribute
        # to predicting the gain.
        self.freq_conv = nn.Sequential(
            nn.Conv1d(channels * 2, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        # FFT along the time dimension
        X_fft = torch.fft.rfft(
            x.float(), dim=-1, norm='ortho'
        )

        # Combine real and imaginary features for mask prediction
        feat = torch.cat(
            [X_fft.real, X_fft.imag], dim=1
        )

        # Real-valued mask: [B, C, F]
        gate = self.freq_conv(feat)

        # Same gain for real and imaginary components.
        # This spectral operation does not rotate phase.
        X_filtered = X_fft * gate

        return torch.fft.irfft(
            X_filtered,
            n=x.shape[-1],
            dim=-1,
            norm='ortho'
        ).to(x.dtype)


class DualDomainBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()

        self.time_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation
        )

        self.spec_gate = SpectralGateBlock(channels)

        self.mix = nn.Conv1d(
            channels * 2,
            channels,
            kernel_size=1
        )

        self.act = nn.GELU()

    def forward(self, x):
        t_out = self.act(self.time_conv(x))
        f_out = self.spec_gate(x)

        combined = torch.cat([t_out, f_out], dim=1)

        return (x + self.mix(combined)) / sqrt(2.0)


class DeepEMI(nn.Module):
    def __init__(self, channels=96, num_blocks=16):
        super().__init__()

        # Raw IQ + log-compressed IQ
        self.in_proj = nn.Conv1d(
            4, channels, kernel_size=3, padding=1
        )

        self.blocks = nn.ModuleList([
            DualDomainBlock(
                channels,
                dilation=2 ** (i % 8)
            )
            for i in range(num_blocks)
        ])

        self.out_proj = nn.Sequential(
            nn.Conv1d(
                channels, channels,
                kernel_size=3, padding=1
            ),
            nn.GELU(),
            nn.Conv1d(channels, 2, kernel_size=1)
        )

        # Exact identity initialization:
        # initial prediction = input
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, x):
        # Preserve original linear IQ information while
        # providing a compressed representation of large amplitudes.
        x_log = torch.sign(x) * torch.log1p(torch.abs(x))

        h = self.in_proj(
            torch.cat([x, x_log], dim=1)
        )

        for block in self.blocks:
            h = block(h)

        # Learn the interference correction through a residual path
        correction = self.out_proj(h)

        return x - correction


def deepemi_physics_loss(pred, target, alpha=0.25):
    # Time-domain reconstruction loss
    l_time = F.mse_loss(pred, target)

    # Frequency-domain magnitude reconstruction loss
    P_fft = torch.abs(
        torch.fft.rfft(pred.float(), dim=-1, norm='ortho')
    )

    T_fft = torch.abs(
        torch.fft.rfft(target.float(), dim=-1, norm='ortho')
    )

    l_freq = F.l1_loss(P_fft, T_fft)

    return l_time + alpha * l_freq
