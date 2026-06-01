"""Decoder: per-node lift → unpool (zero-fill) → GCN×2 (full graph) → linear out.

The unpool step `H = Cᵀ · lift(z)` scatters retained-node features back to
their original positions in the full graph and fills the rest with zeros.
The two GCN layers then propagate information from filled positions to
empty ones — a learned graph-signal interpolation (doc §7.3).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv


class Decoder(nn.Module):
    def __init__(self, latent_dim: int, hidden: int, out_channels: int):
        super().__init__()
        self.lift = nn.Linear(latent_dim, hidden)
        self.dec1 = GCNConv(hidden, hidden)
        self.dec2 = GCNConv(hidden, hidden)
        self.out = nn.Linear(hidden, out_channels)

    def forward(
        self,
        z: Tensor,
        perm: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
        num_nodes_total: int,
    ) -> Tensor:
        h = F.relu(self.lift(z))                                  # (N'_total, hidden)
        # Unpool: scatter back to original positions; rest are zero.
        # `index_copy` is autograd-safe and avoids in-place __setitem__.
        H = h.new_zeros(num_nodes_total, h.size(1))               # (N_total, hidden)
        H = H.index_copy(0, perm, h)
        H = F.relu(self.dec1(H, edge_index, edge_weight))
        H = F.relu(self.dec2(H, edge_index, edge_weight))
        return self.out(H)                                         # (N_total, out_channels)
