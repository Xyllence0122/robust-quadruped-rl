"""Reward scaling by the running standard deviation of the discounted return.

Same logic as gymnasium.wrappers.NormalizeReward (checked against Gymnasium 1.4 source):
    G <- gamma * (1 - terminated) * G + r      (per environment)
    r_scaled = r / sqrt(Var[G] + eps)           (scale only, no mean subtraction)
Only the rewards used for learning are scaled; logged episode returns stay in raw units.
"""

from __future__ import annotations

import torch


class RunningMeanStd:
    """Running mean and variance with the parallel (Chan et al.) update, as in Gymnasium."""

    def __init__(self):
        self.mean, self.var, self.count = 0.0, 1.0, 1e-4

    def update(self, x: torch.Tensor) -> None:
        batch_mean, batch_var, batch_count = x.mean().item(), x.var(unbiased=False).item(), x.numel()
        delta = batch_mean - self.mean
        total = self.count + batch_count
        m2 = self.var * self.count + batch_var * batch_count + delta**2 * self.count * batch_count / total
        self.mean, self.var, self.count = self.mean + delta * batch_count / total, m2 / total, total


class RewardNormalizer:
    def __init__(self, num_envs: int, gamma: float, eps: float = 1e-8):
        self.gamma, self.eps = gamma, eps
        self.discounted = torch.zeros(num_envs)
        self.rms = RunningMeanStd()

    def __call__(self, reward: torch.Tensor, terminated: torch.Tensor) -> torch.Tensor:
        self.discounted = self.discounted * self.gamma * (1.0 - terminated.float()) + reward
        self.rms.update(self.discounted)
        return reward / (self.rms.var + self.eps) ** 0.5
