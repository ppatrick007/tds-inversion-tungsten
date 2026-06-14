# okmc_reverse/gnn/ablate.py
"""Pooling-ablation GNN variants for the P7 size-extrapolation study (analysis-only).

The committed `GeoGNN` (okmc_reverse/gnn/model.py) hard-wires graph pooling to
concat(mean, sum) -> MLP(2H -> H).  To test why the surrogate extrapolates poorly to unseen
larger clusters we need to vary only the pooling readout, holding message passing / bottleneck /
head fixed.  This module defines `PoolGeoGNN`, a drop-in subclass of `GeoGNN` parameterised by
`pool_mode in {"mean", "sum", "mean_sum"}`:

  * "mean"     -> size-intensive readout  : pool = mean_j h_j           (MLP input dim = H)
  * "sum"      -> size-extensive readout  : pool = sum_j h_j            (MLP input dim = H)
  * "mean_sum" -> the committed default   : pool = concat(mean, sum)    (MLP input dim = 2H)

Everything downstream of `_pool` (the 1-D bottleneck z = Linear(H->1) and the head
MLP([z, n_scaled, frac])) is inherited unchanged, so the only moving part across variants is the
pooling aggregation.  This is deliberately a new class so the committed `GeoGNN` / `FullHGNN`
stay byte-identical and their tests stay green.

The fast embed-once training path in `okmc_reverse.gnn.train` (cluster_embeddings / head_predict /
train_model) calls `model._message_passing` and `model._pool` generically, so `PoolGeoGNN` trains
through the existing machinery with no changes there.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from . import model as M
from .model import GeoGNN

POOL_MODES = ("mean", "sum", "mean_sum")


class PoolGeoGNN(GeoGNN):
    """GeoGNN with a configurable graph-pooling readout (mean-only / sum-only / mean+sum).

    Identical to `GeoGNN` except `_pool` aggregates per the chosen `pool_mode`, and `pool_mlp`'s
    input dimension is sized to match (H for a single readout, 2H for the concatenated default).
    """

    def __init__(
        self,
        pool_mode: str = "mean_sum",
        hidden: int = M.H_DEFAULT,
        n_layers: int = 3,
        edge_dim: int = 2,
    ):
        if pool_mode not in POOL_MODES:
            raise ValueError(f"pool_mode must be one of {POOL_MODES}, got {pool_mode!r}")
        super().__init__(hidden=hidden, n_layers=n_layers, edge_dim=edge_dim)
        self.pool_mode = pool_mode
        H = self.hidden
        pool_in = 2 * H if pool_mode == "mean_sum" else H
        # Re-size the pooling MLP to the readout's feature dim (mean/sum -> H; mean+sum -> 2H).
        self.pool_mlp = nn.Sequential(
            nn.Linear(pool_in, H),
            nn.ReLU(),
            nn.Linear(H, H),
        )

    def _pool(self, h, batch, num_graphs) -> torch.Tensor:
        """Per-graph readout per `pool_mode` -> MLP -> [num_graphs, H] graph embedding."""
        H = self.hidden
        sum_pool = torch.zeros(num_graphs, H, dtype=h.dtype, device=h.device)
        sum_pool.index_add_(0, batch, h)
        if self.pool_mode == "sum":
            graph_in = sum_pool
        else:
            counts = torch.zeros(num_graphs, dtype=h.dtype, device=h.device)
            counts.index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
            counts = counts.clamp(min=1.0).unsqueeze(1)
            mean_pool = sum_pool / counts
            if self.pool_mode == "mean":
                graph_in = mean_pool
            else:  # mean_sum
                graph_in = torch.cat([mean_pool, sum_pool], dim=1)
        return self.pool_mlp(graph_in)
