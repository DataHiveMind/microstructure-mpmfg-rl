from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
from torch.distributions import Normal


def _mlp(in_dim: int, hidden_dims: Sequence[int], out_dim: int, layer_norm: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, int(h)))
        if layer_norm:
            layers.append(nn.LayerNorm(int(h)))
        layers.append(nn.SiLU())
        prev = int(h)
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian policy with bounded action scaling and exact log-prob for OMD KL."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 2.0

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_dims: Sequence[int],
        act_low: torch.Tensor,
        act_high: torch.Tensor,
        layer_norm: bool = True,
    ) -> None:
        super().__init__()
        self.backbone = _mlp(obs_dim, hidden_dims[:-1], int(hidden_dims[-1]), layer_norm=layer_norm)
        self.act_fn = nn.SiLU()
        self.mean_head = nn.Linear(int(hidden_dims[-1]), act_dim)
        self.log_std_head = nn.Linear(int(hidden_dims[-1]), act_dim)

        scale = 0.5 * (act_high - act_low)
        bias = 0.5 * (act_high + act_low)
        self.register_buffer("act_scale", scale)
        self.register_buffer("act_bias", bias)
        self.register_buffer("log_scale_sum", torch.log(scale + 1e-8).sum())

    def _dist(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.act_fn(self.backbone(obs))
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std.exp()

    def sample(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, std = self._dist(obs)
        dist = Normal(mean, std)
        z = dist.rsample()
        y = torch.tanh(z)
        act = y * self.act_scale + self.act_bias

        # Change-of-variables Jacobian correction for tanh + affine rescaling
        log_prob = dist.log_prob(z) - torch.log(1.0 - y.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True) - self.log_scale_sum
        mean_act = torch.tanh(mean) * self.act_scale + self.act_bias
        return act, log_prob, mean_act

    def log_prob(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """Evaluates log pi(act | obs) for KL regularization against a prior iterate."""
        mean, std = self._dist(obs)
        y = ((act - self.act_bias) / (self.act_scale + 1e-8)).clamp(-1.0 + 1e-5, 1.0 - 1e-5)
        z = 0.5 * torch.log((1.0 + y) / (1.0 - y))  # stable atanh
        dist = Normal(mean, std)
        lp = dist.log_prob(z) - torch.log(1.0 - y.pow(2) + 1e-6)
        return lp.sum(dim=-1, keepdim=True) - self.log_scale_sum

    @torch.no_grad()
    def act(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        act, _, mean_act = self.sample(obs)
        return mean_act if deterministic else act


class TwinCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden_dims: Sequence[int], layer_norm: bool = True) -> None:
        super().__init__()
        self.q1 = _mlp(obs_dim + act_dim, hidden_dims, 1, layer_norm=layer_norm)
        self.q2 = _mlp(obs_dim + act_dim, hidden_dims, 1, layer_norm=layer_norm)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([obs, act], dim=-1)
        return self.q1(x), self.q2(x)


class TensorReplayBuffer:
    """GPU-resident ring buffer for fast batched SAC updates."""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int, device: torch.device) -> None:
        self.capacity = int(capacity)
        self.device = device
        self.obs = torch.zeros((self.capacity, obs_dim), device=device)
        self.act = torch.zeros((self.capacity, act_dim), device=device)
        self.rew = torch.zeros((self.capacity, 1), device=device)
        self.next_obs = torch.zeros((self.capacity, obs_dim), device=device)
        self.done = torch.zeros((self.capacity, 1), device=device)
        self.ptr = 0
        self.size = 0

    def add_batch(self, batch: dict[str, torch.Tensor]) -> None:
        n = batch["obs"].shape[0]
        if n >= self.capacity:
            sl = slice(n - self.capacity, n)
            self.obs.copy_(batch["obs"][sl])
            self.act.copy_(batch["act"][sl])
            self.rew.copy_(batch["rew"][sl])
            self.next_obs.copy_(batch["next_obs"][sl])
            self.done.copy_(batch["done"][sl])
            self.ptr = 0
            self.size = self.capacity
            return

        end = self.ptr + n
        if end <= self.capacity:
            self.obs[self.ptr:end] = batch["obs"]
            self.act[self.ptr:end] = batch["act"]
            self.rew[self.ptr:end] = batch["rew"]
            self.next_obs[self.ptr:end] = batch["next_obs"]
            self.done[self.ptr:end] = batch["done"]
        else:
            first = self.capacity - self.ptr
            rem = n - first
            self.obs[self.ptr:] = batch["obs"][:first]
            self.act[self.ptr:] = batch["act"][:first]
            self.rew[self.ptr:] = batch["rew"][:first]
            self.next_obs[self.ptr:] = batch["next_obs"][:first]
            self.done[self.ptr:] = batch["done"][:first]
            self.obs[:rem] = batch["obs"][first:]
            self.act[:rem] = batch["act"][first:]
            self.rew[:rem] = batch["rew"][first:]
            self.next_obs[:rem] = batch["next_obs"][first:]
            self.done[:rem] = batch["done"][first:]
        self.ptr = end % self.capacity
        self.size = min(self.capacity, self.size + n)

    def sample(self, batch_size: int) -> tuple[torch.Tensor, ...]:
        idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        return self.obs[idx], self.act[idx], self.rew[idx], self.next_obs[idx], self.done[idx]