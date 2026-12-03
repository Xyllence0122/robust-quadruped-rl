"""Actor and critic networks for mini PPO (see docs/THEORY_NOTES.md §3, §8, §13).

Data shapes:
    obs      : (B, obs_dim) float32
    action   : (B, act_dim) float32, unbounded (the env wrapper clips to the action box)
    log_prob : (B,)  sum over action dims, because the Gaussian is diagonal
    entropy  : (B,)
    value    : (B,)

Conventions follow CleanRL's ppo_continuous_action.py: tanh hidden layers,
orthogonal init with gain sqrt(2) for hidden layers, 0.01 for the policy mean
head (start near mu = 0) and 1.0 for the value head, and a state-independent
learnable log_std.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.distributions import Normal


def _layer(in_dim: int, out_dim: int, gain: float) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(in_dim: int, hidden: tuple[int, ...], out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers += [_layer(prev, h, math.sqrt(2)), nn.Tanh()]
        prev = h
    layers.append(_layer(prev, out_dim, out_gain))
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """pi_theta(a|o) = N(mu_theta(o), diag(exp(log_std))^2)."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (64, 64), init_log_std: float = 0.0):
        super().__init__()
        self.mean = mlp(obs_dim, hidden, act_dim, out_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))

    def distribution(self, obs: torch.Tensor) -> Normal:
        mu = self.mean(obs)
        return Normal(mu, self.log_std.exp().expand_as(mu))

    def act(self, obs: torch.Tensor, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (action, log_prob). Deterministic mode returns the mean (used in evaluation)."""
        dist = self.distribution(obs)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1)

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (log_prob, entropy) of given actions under the current policy (used in the PPO update)."""
        dist = self.distribution(obs)
        return dist.log_prob(action).sum(-1), dist.entropy().sum(-1)


class Critic(nn.Module):
    """V_phi(o)."""

    def __init__(self, obs_dim: int, hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        self.v = mlp(obs_dim, hidden, 1, out_gain=1.0)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.v(obs).squeeze(-1)
