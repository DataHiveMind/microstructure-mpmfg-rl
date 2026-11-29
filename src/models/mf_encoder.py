from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class MomentEncoder(nn.Module):
    """Projects fixed sufficient-statistic mean-field moments into an embedding."""

    def __init__(self, in_dim: int, hidden_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
            nn.SiLU(),
        )

    def forward(self, mf_stats: torch.Tensor) -> torch.Tensor:
        return self.net(mf_stats)


class DeepSetsEncoder(nn.Module):
    """Permutation-invariant DeepSets encoder over raw particle ensembles (B, M, D)."""

    def __init__(self, particle_dim: int, hidden_dim: int, embed_dim: int) -> None:
        super().__init__()
        self.phi = nn.Sequential(
            nn.Linear(particle_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.rho = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, particles: torch.Tensor) -> torch.Tensor:
        h = self.phi(particles)
        pooled = torch.cat([h.mean(dim=1), h.std(dim=1) + 1e-6], dim=-1)
        return self.rho(pooled)


def build_mf_encoder(net_cfg: dict[str, Any], in_dim: int) -> nn.Module:
    enc_cfg = net_cfg.get("mf_encoder", {})
    enc_type = enc_cfg.get("type", "moments")
    hidden_dim = int(enc_cfg.get("hidden_dim", 64))
    embed_dim = int(enc_cfg.get("embed_dim", 16))
    if enc_type == "deepsets":
        return DeepSetsEncoder(in_dim, hidden_dim, embed_dim)
    return MomentEncoder(in_dim, hidden_dim, embed_dim)