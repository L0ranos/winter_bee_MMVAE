"""Building blocks: modality experts (encoders) and decoder heads.

Experts map one modality's context ``[B, T, dim]`` to a diagonal Gaussian ``(mu, logvar)`` of shape ``[B, z_dim]``.
Heads map the shared decoder trunk output ``[B, T, trunk_dim]`` to that modality's features ``[B, T, dim]``.
The ``spec`` argument is a :class:`mmvae.modality.ModalitySpec`.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class GaussianReadout(nn.Module):
    """Linear maps to mu and logvar, with an optional smooth floor on the variance."""

    def __init__(self, in_dim: int, z_dim: int, min_var: float = 0.0) -> None:
        super().__init__()
        self.fc_mu = nn.Linear(in_dim, z_dim)
        self.fc_logvar = nn.Linear(in_dim, z_dim)
        self.min_logvar = math.log(min_var) if min_var > 0 else None

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logvar = self.fc_logvar(h)
        if self.min_logvar is not None:
            # A variance floor bounds this expert's precision, i.e. its weight in the product of experts.
            logvar = self.min_logvar + F.softplus(logvar - self.min_logvar)
        return self.fc_mu(h), logvar


def lstm_summary(lstm: nn.LSTM, x: torch.Tensor) -> torch.Tensor:
    """Final hidden state of the top layer concatenated with the time-mean of its outputs: [B, 2 * hidden]."""
    out, (h_n, _) = lstm(x)
    return torch.cat([h_n[-1], out.mean(dim=1)], dim=-1)


def _lstm(in_dim: int, hidden_dim: int, layers: int, dropout: float) -> nn.LSTM:
    return nn.LSTM(in_dim, hidden_dim, num_layers=layers, dropout=dropout if layers > 1 else 0.0, batch_first=True)


class LSTMEncoder(nn.Module):
    """Expert of the ``sequence`` kind: an LSTM over the raw features."""

    def __init__(self, spec, z_dim: int, dropout: float) -> None:
        super().__init__()
        self.lstm = _lstm(spec.dim, spec.hidden_dim, spec.layers, dropout)
        self.readout = GaussianReadout(2 * spec.hidden_dim, z_dim, spec.min_var)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.readout(lstm_summary(self.lstm, x))


class SpectralEncoder(nn.Module):
    """Expert of the ``spectrum`` kind: a 1-D CNN over the features of every frame, then an LSTM over time."""

    def __init__(self, spec, z_dim: int, dropout: float) -> None:
        super().__init__()
        opts = spec.options
        kernel = opts["conv_kernel"]
        layers: list[nn.Module] = []
        in_ch = 1
        for out_ch in opts["conv_channels"]:
            layers += [nn.Conv1d(in_ch, out_ch, kernel, stride=2, padding=kernel // 2), nn.ReLU()]
            in_ch = out_ch
        self.conv = nn.Sequential(*layers)
        # Max pooling keeps narrow spectral peaks that average pooling would smear out.
        self.pool = nn.AdaptiveMaxPool1d(opts["pooled_bins"])
        pooled_dim = in_ch * opts["pooled_bins"]
        if opts["bottleneck_dim"] > 0:
            self.bottleneck: nn.Module = nn.Sequential(nn.Linear(pooled_dim, opts["bottleneck_dim"]), nn.ReLU())
            lstm_in = opts["bottleneck_dim"]
        else:
            self.bottleneck = nn.Identity()
            lstm_in = pooled_dim
        self.time_pool = int(opts["time_pool"])
        self.lstm = _lstm(lstm_in, spec.hidden_dim, spec.layers, dropout)
        self.readout = GaussianReadout(2 * spec.hidden_dim, z_dim, spec.min_var)

    def frame_features(self, x: torch.Tensor) -> torch.Tensor:
        """Per-frame CNN features [B, T', F]; with time_pool > 1 averaged over end-aligned blocks of frames."""
        b, t, d = x.shape
        h = self.pool(self.conv(x.reshape(b * t, 1, d))).reshape(b, t, -1)
        if self.time_pool > 1:
            n_blocks = max(1, t // self.time_pool)
            keep = min(t, n_blocks * self.time_pool)
            h = h[:, t - keep :].reshape(b, n_blocks, keep // n_blocks, -1).mean(dim=2)
        return self.bottleneck(h)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.readout(lstm_summary(self.lstm, self.frame_features(x)))


class LSTMHead(nn.Module):
    """Head of the ``sequence`` kind: an LSTM over the trunk output, dropout, and a linear map to the features."""

    def __init__(self, spec, trunk_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        self.lstm = _lstm(trunk_dim, hidden_dim, layers, dropout)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_dim, spec.dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.out(self.dropout(self.lstm(h)[0]))


class SpectralHead(nn.Module):
    """Head of the ``spectrum`` kind: mirrors the spectral expert's CNN with transposed convolutions per step.

    The head width/depth/dropout settings of the decoder apply to sequence heads only.
    """

    def __init__(self, spec, trunk_dim: int, hidden_dim: int, layers: int, dropout: float) -> None:
        super().__init__()
        opts = spec.options
        kernel, pad = opts["conv_kernel"], opts["conv_kernel"] // 2
        channels = list(reversed(opts["conv_channels"]))
        self.first_channels, self.pooled_bins = channels[0], opts["pooled_bins"]
        self.proj = nn.Linear(trunk_dim, self.first_channels * self.pooled_bins)
        layers_: list[nn.Module] = []
        length = self.pooled_bins
        for i, out_ch in enumerate(channels[1:] + [1]):
            layers_.append(nn.ConvTranspose1d(channels[i], out_ch, kernel, stride=2, padding=pad, output_padding=1))
            if i < len(channels) - 1:
                layers_.append(nn.ReLU())
            length = 2 * (length - 1) - 2 * pad + kernel + 1
        self.deconv = nn.Sequential(*layers_)
        self.deconv_len = length
        # A learned map to every feature: interpolation could not represent sharp spectral peaks.
        self.out = nn.Linear(length, spec.dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        b, t, _ = h.shape
        x = self.proj(h.reshape(b * t, -1)).reshape(b * t, self.first_channels, self.pooled_bins)
        return self.out(self.deconv(x).reshape(b * t, self.deconv_len)).reshape(b, t, -1)


def step_encoding(steps: torch.Tensor, n_features: int) -> torch.Tensor:
    """Sinusoidal encoding [T, n_features] of integer step offsets."""
    half = n_features // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=steps.device, dtype=torch.float32) / max(half, 1))
    angles = steps.to(torch.float32)[:, None] * freqs[None, :]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
