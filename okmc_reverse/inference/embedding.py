"""1D-CNN embedding net that compresses a log-TDS curve into a summary vector.

Kept deliberately small (two conv layers + adaptive pool + linear): the P3 dataset is only
1000 curves, so a heavy net would overfit and slow training. Maps (B, n_in) -> (B, out_dim).
"""
from __future__ import annotations

import torch
from torch import nn


class CurveEmbedding(nn.Module):
    def __init__(self, n_in: int, out_dim: int = 16):
        super().__init__()
        self.n_in = n_in
        self.out_dim = out_dim
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, n_in) -> (B, 1, n_in) -> conv -> (B, 16, 8) -> (B, out_dim)
        return self.head(self.conv(x.unsqueeze(1)))


class MultiCurveEmbedding(nn.Module):
    """K-channel 1D-CNN that compresses a stack of K TDS curves into a summary vector.

    Identical to ``CurveEmbedding`` except the first conv reads ``n_curves`` input channels
    (one per heating rate) instead of 1, so the K curves of a multi-beta config are fused.
    Maps (B, K, n_in) -> (B, out_dim). The input is already channel-first (K is the channel
    axis), so no unsqueeze is applied -- sbi feeds the observation through here as (B, K, n_in)
    after its (per-element) z-scoring standardizing net.
    """

    def __init__(self, n_in: int, n_curves: int, out_dim: int = 16):
        super().__init__()
        self.n_in = n_in
        self.n_curves = n_curves
        self.out_dim = out_dim
        self.conv = nn.Sequential(
            nn.Conv1d(n_curves, 16, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 16, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(16 * 8, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, K, n_in) -> conv (K input channels) -> (B, 16, 8) -> (B, out_dim)
        return self.head(self.conv(x))
