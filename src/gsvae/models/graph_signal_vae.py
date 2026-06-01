"""Graph-Signal VAE: encoder + Gaussian bottleneck + decoder, with the
p_v-weighted KL loss from doc §6.1 / §9.2.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from gsvae.models.decoder import Decoder
from gsvae.models.encoder import Encoder


class GraphSignalVAE(nn.Module):
    """End-to-end model: forward + reparameterize + loss.

    Construct with the dataset's precomputed densified adjacency:

        model = GraphSignalVAE(
            in_channels=1, hidden=64, latent_dim=16, pool_ratio=0.2,
            edge_index_p=ds.edge_index_p,
            edge_weight_p=ds.edge_weight_p,
            num_nodes_per_graph=ds.N,
        )
    """

    def __init__(
        self,
        in_channels: int,
        hidden: int,
        latent_dim: int,
        pool_ratio: float,
        edge_index_p: Tensor,
        edge_weight_p: Tensor,
        num_nodes_per_graph: int,
    ):
        super().__init__()
        self.encoder = Encoder(
            in_channels=in_channels,
            hidden=hidden,
            latent_dim=latent_dim,
            pool_ratio=pool_ratio,
            edge_index_p=edge_index_p,
            edge_weight_p=edge_weight_p,
            num_nodes_per_graph=num_nodes_per_graph,
        )
        self.decoder = Decoder(
            latent_dim=latent_dim,
            hidden=hidden,
            out_channels=in_channels,
        )

    def reparameterize(self, mu: Tensor, logvar: Tensor) -> Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, data) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        edge_weight = getattr(data, "edge_weight", None)
        mu, logvar, perm, score, _batch_pool = self.encoder(
            data.x, data.edge_index, edge_weight, data.batch
        )
        z = self.reparameterize(mu, logvar)
        x_rec = self.decoder(
            z, perm, data.edge_index, edge_weight, data.num_nodes
        )
        return x_rec, mu, logvar, score, perm

    def loss(
        self,
        data,
        x_rec: Tensor,
        mu: Tensor,
        logvar: Tensor,
        score: Tensor,
        beta: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """L = L_rec + β · L_feat.

        L_rec = MSE(x_rec, data.x), per-element mean.
        L_feat = mean over retained nodes of `p_v · KL_v`, where
                 `KL_v = ½ Σ_d (μ² + σ² − 1 − log σ²)` is the per-node KL
                 of N(μ_v, σ²_v) ‖ N(0, I).

        Both averaging conventions match doc §9.2 reference code so the doc's
        β grid keeps its calibration.
        """
        loss_rec = F.mse_loss(x_rec, data.x, reduction="mean")

        kl_per_node = 0.5 * (
            mu.pow(2) + logvar.exp() - 1.0 - logvar
        ).sum(dim=-1)                                 # (N'_total,)
        loss_feat = (score.squeeze() * kl_per_node).mean()

        loss_total = loss_rec + beta * loss_feat
        return loss_total, loss_rec, loss_feat
