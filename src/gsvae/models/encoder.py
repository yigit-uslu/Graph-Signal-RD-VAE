"""Encoder: GCN×2 (full graph) → TopKPooling → GCN (post-pool subgraph) → Gaussian head.

The post-pool GCN (`enc3`) operates on `C (I+A)^p Cᵀ` — the subgraph induced
by the retained nodes on the precomputed densified adjacency. With p=1 this
reduces to `CACᵀ + I_{N'}` (i.e., the original subgraph with self-loops).
With p≥2 it adds multi-hop connectivity, robust to the empty-edge pathology
of doc §9.6.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv, TopKPooling


class Encoder(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden: int,
        latent_dim: int,
        pool_ratio: float,
        edge_index_p: Tensor,        # (2, E_p) for one graph
        edge_weight_p: Tensor,       # (E_p,) for one graph
        num_nodes_per_graph: int,
    ):
        super().__init__()
        # Full-graph layers: PyG's default add_self_loops=True is correct.
        self.enc1 = GCNConv(in_channels, hidden)
        self.enc2 = GCNConv(hidden, hidden)
        # nonlinearity='sigmoid' so scores live in (0, 1) and the doc's
        # spike-and-slab loss `loss_feat = sum_v p_v · KL_v` is well-defined.
        # PyG's default 'tanh' yields scores in (-1, 1) which is incompatible.
        self.pool = TopKPooling(hidden, ratio=pool_ratio, nonlinearity="sigmoid")
        # Subgraph layer: self-loops are baked into (I+A)^p, so disable PyG's
        # auto-add to avoid double-counting the diagonal.
        self.enc3 = GCNConv(hidden, hidden, add_self_loops=False)
        self.fc_mu = nn.Linear(hidden, latent_dim)
        self.fc_logvar = nn.Linear(hidden, latent_dim)

        # Single-graph buffers for the densified adjacency. Replicated per
        # batch in `_extract_subgraph`. Non-persistent — model state_dict
        # doesn't carry the dataset's graph topology.
        self.register_buffer("edge_index_p_single", edge_index_p, persistent=False)
        self.register_buffer("edge_weight_p_single", edge_weight_p, persistent=False)
        self.num_nodes_per_graph = num_nodes_per_graph

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
        batch: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        # Full graph
        h = F.relu(self.enc1(x, edge_index, edge_weight))
        h = F.relu(self.enc2(h, edge_index, edge_weight))

        # TopK pooling. h_pool is already gated: h_pool == h[perm] * score[:, None].
        h_pool, _, _, batch_pool, perm, score = self.pool(
            h, edge_index, edge_attr=edge_weight, batch=batch
        )

        # Build the (I+A)^p induced subgraph on retained nodes.
        edge_pool_p, edge_weight_pool_p = self._extract_subgraph(perm, batch)

        # Subgraph GCN
        h_pool = F.relu(self.enc3(h_pool, edge_pool_p, edge_weight_pool_p))

        mu = self.fc_mu(h_pool)
        logvar = self.fc_logvar(h_pool)
        return mu, logvar, perm, score, batch_pool

    def _extract_subgraph(
        self, perm: Tensor, batch: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Replicate (I+A)^p across the batch and restrict to retained nodes.

        We bypass `torch_geometric.utils.subgraph` because PyG's relabeling
        sorts by original node id, which does not match the order of `perm`
        in `h_pool`. We build the relabel map explicitly so the returned edge
        indices align with `h_pool`'s row ordering.
        """
        device = perm.device
        N_per = self.num_nodes_per_graph
        B = int(batch.max().item()) + 1 if batch.numel() > 0 else 0

        # Replicate edge_index_p across B graphs, offsetting by N_per per graph.
        E_per = self.edge_index_p_single.size(1)
        offsets = (
            torch.arange(B, device=device, dtype=torch.long) * N_per
        ).view(B, 1, 1)
        batched_ei = (
            (self.edge_index_p_single.unsqueeze(0) + offsets)
            .permute(1, 0, 2)
            .reshape(2, B * E_per)
        )
        batched_ew = self.edge_weight_p_single.repeat(B)

        # Relabel original-node-id → row index in h_pool.
        N_total = B * N_per
        relabel = torch.full((N_total,), -1, dtype=torch.long, device=device)
        relabel[perm] = torch.arange(perm.size(0), device=device, dtype=torch.long)

        src = batched_ei[0]
        dst = batched_ei[1]
        src_r = relabel[src]
        dst_r = relabel[dst]
        keep = (src_r >= 0) & (dst_r >= 0)

        edge_pool_p = torch.stack([src_r[keep], dst_r[keep]], dim=0)
        edge_weight_pool_p = batched_ew[keep]
        return edge_pool_p, edge_weight_pool_p
