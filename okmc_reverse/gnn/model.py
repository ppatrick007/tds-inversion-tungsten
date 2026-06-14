# okmc_reverse/gnn/model.py
"""Pure-PyTorch message-passing GNN surrogate of the DFT-calibrated H-binding oracle.

A `GeoGNN` reads a vacancy-cluster graph (nodes = vacant sites; node feat = vacant 1NN/2NN
coordination fractions; directed 1NN/2NN edges with a shell one-hot) and predicts the de-trapping
energy E_d for a given (n, frac=m/M) occupancy fraction.  The architecture squeezes the whole graph
through a *1-D geometry bottleneck* z = Linear(H -> 1), the scalar that later distills into the
dimensionless descriptor tau; the prediction head combines z with the scalar context (n_scaled, frac).

There is deliberately no torch_geometric dependency: scatter/aggregation is done manually with
`index_add_`, so the model is permutation-invariant (sum aggregation + mean/sum pooling) and
size-extensive (no fixed node/edge counts anywhere).

Batching: `collate_examples` packs a list of (graph, example) records into a single big graph
(node tensors concatenated, edges re-indexed via per-graph node offsets) plus a `batch` index
mapping every node to its graph, and per-example (graph_id, n_scaled, frac).  `forward(batch)`
returns one E_pred per example; `embed_z(graph)` returns the scalar bottleneck z for one cluster
(used by the tau-distillation stage).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

H_DEFAULT = 64
N_SCALE = 40.0  # n_scaled = n / 40 (max sampled cluster size in the dataset)


@dataclass
class GraphBatch:
    """A packed batch of graphs + examples for `GeoGNN.forward`.

    node_feat : [Ntot, 2]   concatenated node features of all graphs
    edge_index: [Etot, 2]   (src, dst) rows; indices into the *concatenated* node tensor
    edge_feat : [Etot, 2]   shell one-hot per directed edge
    batch     : [Ntot]      graph id of each node (for pooling)
    num_graphs: int         number of packed graphs
    graph_id  : [Nex]       which packed graph each example refers to
    n_scaled  : [Nex]       n / 40 per example
    frac      : [Nex]       m / M per example
    """

    node_feat: torch.Tensor
    edge_index: torch.Tensor
    edge_feat: torch.Tensor
    batch: torch.Tensor
    num_graphs: int
    graph_id: torch.Tensor
    n_scaled: torch.Tensor
    frac: torch.Tensor

    def to(self, device) -> "GraphBatch":
        return GraphBatch(
            node_feat=self.node_feat.to(device),
            edge_index=self.edge_index.to(device),
            edge_feat=self.edge_feat.to(device),
            batch=self.batch.to(device),
            num_graphs=self.num_graphs,
            graph_id=self.graph_id.to(device),
            n_scaled=self.n_scaled.to(device),
            frac=self.frac.to(device),
        )


def _as_tensor(x, dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def collate_graph(node_feat, edge_index, edge_feat) -> dict:
    """Turn one graph's raw arrays into tensors with the conventions GeoGNN expects."""
    nf = _as_tensor(node_feat, torch.float32)
    ei = _as_tensor(np.asarray(edge_index).reshape(-1, 2), torch.long)
    ef = _as_tensor(np.asarray(edge_feat).reshape(-1, 2), torch.float32)
    return {"node_feat": nf, "edge_index": ei, "edge_feat": ef}


def collate_examples(records) -> GraphBatch:
    """Pack a list of records into a single `GraphBatch`.

    Each record is a dict with:
      node_feat  [Ni, 2], edge_index [Ei, 2] (src,dst), edge_feat [Ei, 2],
      n (int/float), frac (float).
    Graphs are concatenated; edge indices are shifted by the running node offset so every edge
    indexes into the concatenated node tensor.  One example is emitted per record (graph).
    """
    node_feats: list[torch.Tensor] = []
    edge_indices: list[torch.Tensor] = []
    edge_feats: list[torch.Tensor] = []
    batch_idx: list[torch.Tensor] = []
    graph_ids: list[int] = []
    n_scaled: list[float] = []
    fracs: list[float] = []

    offset = 0
    for gid, rec in enumerate(records):
        g = collate_graph(rec["node_feat"], rec["edge_index"], rec["edge_feat"])
        ni = g["node_feat"].shape[0]
        node_feats.append(g["node_feat"])
        # shift edge indices into the concatenated node tensor
        ei = g["edge_index"]
        if ei.numel() > 0:
            edge_indices.append(ei + offset)
            edge_feats.append(g["edge_feat"])
        batch_idx.append(torch.full((ni,), gid, dtype=torch.long))
        graph_ids.append(gid)
        n_scaled.append(float(rec["n"]) / N_SCALE)
        fracs.append(float(rec["frac"]))
        offset += ni

    node_feat = torch.cat(node_feats, dim=0)
    if edge_indices:
        edge_index = torch.cat(edge_indices, dim=0)
        edge_feat = torch.cat(edge_feats, dim=0)
    else:
        edge_index = torch.zeros((0, 2), dtype=torch.long)
        edge_feat = torch.zeros((0, 2), dtype=torch.float32)
    batch = torch.cat(batch_idx, dim=0)

    return GraphBatch(
        node_feat=node_feat,
        edge_index=edge_index,
        edge_feat=edge_feat,
        batch=batch,
        num_graphs=len(records),
        graph_id=torch.as_tensor(graph_ids, dtype=torch.long),
        n_scaled=torch.as_tensor(n_scaled, dtype=torch.float32),
        frac=torch.as_tensor(fracs, dtype=torch.float32),
    )


class GeoGNN(nn.Module):
    """Message-passing GNN with a 1-D geometry bottleneck.

    K message-passing layers (sum aggregation via index_add_) -> mean+sum graph pooling ->
    bottleneck z = Linear(H -> 1) -> head E_pred = MLP([z, n_scaled, frac]).
    """

    def __init__(self, hidden: int = H_DEFAULT, n_layers: int = 3, edge_dim: int = 2):
        super().__init__()
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.edge_dim = int(edge_dim)
        H = self.hidden

        # node encoder Linear(2 -> H)
        self.node_encoder = nn.Linear(2, H)

        # per-layer message + update MLPs
        self.msg_mlps = nn.ModuleList()
        self.upd_mlps = nn.ModuleList()
        for _ in range(self.n_layers):
            self.msg_mlps.append(
                nn.Sequential(
                    nn.Linear(2 * H + edge_dim, H),
                    nn.ReLU(),
                    nn.Linear(H, H),
                )
            )
            self.upd_mlps.append(
                nn.Sequential(
                    nn.Linear(2 * H, H),
                    nn.ReLU(),
                    nn.Linear(H, H),
                )
            )

        # graph pooling: concat(mean, sum) -> [2H] -> MLP(2H -> H)
        self.pool_mlp = nn.Sequential(
            nn.Linear(2 * H, H),
            nn.ReLU(),
            nn.Linear(H, H),
        )

        # 1-D geometry bottleneck
        self.bottleneck = nn.Linear(H, 1)

        # head: MLP([z, n_scaled, frac] -> 1)
        self.head = nn.Sequential(
            nn.Linear(3, H),
            nn.ReLU(),
            nn.Linear(H, 1),
        )

    # ------------------------------------------------------------------ #
    # core message passing
    # ------------------------------------------------------------------ #
    def _message_passing(self, node_feat, edge_index, edge_feat) -> torch.Tensor:
        """Run K mp layers; returns per-node hidden states [N, H]."""
        h = self.node_encoder(node_feat)  # [N, H]
        n_nodes = h.shape[0]
        has_edges = edge_index.numel() > 0
        if has_edges:
            src = edge_index[:, 0]  # i (source)
            dst = edge_index[:, 1]  # j (target)

        for layer in range(self.n_layers):
            if has_edges:
                # message m = MLP([h_i, h_j, edge_feat]) for directed edge i->j
                h_i = h[src]
                h_j = h[dst]
                msg_in = torch.cat([h_i, h_j, edge_feat], dim=1)
                msg = self.msg_mlps[layer](msg_in)  # [E, H]
                # aggregate to target nodes by sum via index_add_ (manual scatter)
                agg = torch.zeros(n_nodes, self.hidden, dtype=msg.dtype, device=msg.device)
                agg.index_add_(0, dst, msg)
            else:
                agg = torch.zeros(n_nodes, self.hidden, dtype=h.dtype, device=h.device)

            # node update h_j <- h_j + MLP([h_j, agg_j])
            upd = self.upd_mlps[layer](torch.cat([h, agg], dim=1))
            h = h + upd
            h = torch.relu(h)  # ReLU between layers

        return h

    def _pool(self, h, batch, num_graphs) -> torch.Tensor:
        """Per-graph concat(mean, sum) -> MLP -> [num_graphs, H] graph embedding."""
        H = self.hidden
        sum_pool = torch.zeros(num_graphs, H, dtype=h.dtype, device=h.device)
        sum_pool.index_add_(0, batch, h)
        counts = torch.zeros(num_graphs, dtype=h.dtype, device=h.device)
        counts.index_add_(0, batch, torch.ones_like(batch, dtype=h.dtype))
        counts = counts.clamp(min=1.0).unsqueeze(1)
        mean_pool = sum_pool / counts
        graph_in = torch.cat([mean_pool, sum_pool], dim=1)  # [num_graphs, 2H]
        return self.pool_mlp(graph_in)  # [num_graphs, H]

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def graph_z(self, node_feat, edge_index, edge_feat, batch, num_graphs) -> torch.Tensor:
        """Per-graph 1-D bottleneck coordinate z for a packed batch -> [num_graphs]."""
        h = self._message_passing(node_feat, edge_index, edge_feat)
        h_graph = self._pool(h, batch, num_graphs)  # [num_graphs, H]
        z = self.bottleneck(h_graph)  # [num_graphs, 1]
        return z.squeeze(1)

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        """E_pred per example -> [Nex]."""
        z = self.graph_z(
            batch.node_feat, batch.edge_index, batch.edge_feat, batch.batch, batch.num_graphs
        )  # [num_graphs]
        z_ex = z[batch.graph_id]  # gather z for each example's graph
        head_in = torch.stack(
            [z_ex, batch.n_scaled.to(z_ex.dtype), batch.frac.to(z_ex.dtype)], dim=1
        )  # [Nex, 3]
        e_pred = self.head(head_in)  # [Nex, 1]
        return e_pred.squeeze(1)

    def embed_z(self, graph) -> float:
        """Return the scalar bottleneck z for a single cluster graph (for tau distillation).

        `graph` is a dict with node_feat [N,2], edge_index [E,2] (src,dst), edge_feat [E,2].
        """
        g = collate_graph(graph["node_feat"], graph["edge_index"], graph["edge_feat"])
        device = next(self.parameters()).device
        node_feat = g["node_feat"].to(device)
        edge_index = g["edge_index"].to(device)
        edge_feat = g["edge_feat"].to(device)
        n_nodes = node_feat.shape[0]
        batch = torch.zeros(n_nodes, dtype=torch.long, device=device)
        z = self.graph_z(node_feat, edge_index, edge_feat, batch, num_graphs=1)
        return float(z.reshape(()).item())
