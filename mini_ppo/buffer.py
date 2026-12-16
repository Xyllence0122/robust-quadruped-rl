"""Rollout storage and Generalized Advantage Estimation (docs/THEORY_NOTES.md §9-§10).

Data shapes, with T steps per rollout and E parallel environments:
    obs        : (T, E, obs_dim)
    actions    : (T, E, act_dim)
    log_probs  : (T, E)  log pi_old(a_t | o_t), needed for the PPO ratio
    rewards    : (T, E)
    values     : (T, E)  V(s_t)
    next_values: (T, E)  V(s'_t), where s'_t is the TRUE next state. When an episode ends at t,
                         s'_t is the final state before reset, not the first state of the next episode.
    terminated : (T, E)  the MDP really ended at t (no future reward)
    dones      : (T, E)  terminated OR truncated: the episode ended at t, so t+1 belongs to a new one
"""

from __future__ import annotations

from collections.abc import Iterator

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (advantages, returns), both (T, E).

    delta_t = r_t + gamma * (1 - terminated_t) * V(s'_t) - V(s_t)
    A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}
    R_t     = A_t + V(s_t)          (target for the critic)

    terminated_t zeroes the bootstrap (no future after a real ending).
    done_t cuts the recursion (the next step is a different episode), for both
    terminations and truncations. A truncated step still bootstraps from V(s'_t).
    """
    not_terminal = 1.0 - terminated.float()
    not_done = 1.0 - dones.float()
    deltas = rewards + gamma * not_terminal * next_values - values

    advantages = torch.zeros_like(rewards)
    running = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        running = deltas[t] + gamma * lam * not_done[t] * running
        advantages[t] = running
    return advantages, advantages + values


class RolloutBuffer:
    """Fixed-size storage for one on-policy rollout of T steps from E environments."""

    def __init__(self, num_steps: int, num_envs: int, obs_dim: int, act_dim: int):
        self.T, self.E = num_steps, num_envs
        self.obs = torch.zeros(num_steps, num_envs, obs_dim)
        self.actions = torch.zeros(num_steps, num_envs, act_dim)
        self.log_probs = torch.zeros(num_steps, num_envs)
        self.rewards = torch.zeros(num_steps, num_envs)
        self.values = torch.zeros(num_steps, num_envs)
        self.next_values = torch.zeros(num_steps, num_envs)
        self.terminated = torch.zeros(num_steps, num_envs, dtype=torch.bool)
        self.dones = torch.zeros(num_steps, num_envs, dtype=torch.bool)
        self.step = 0
        self.advantages: torch.Tensor | None = None
        self.returns: torch.Tensor | None = None

    def add(self, obs, action, log_prob, reward, value, next_value, terminated, done) -> None:
        if self.step >= self.T:
            raise RuntimeError("buffer is full; call reset() after the update")
        t = self.step
        self.obs[t], self.actions[t], self.log_probs[t] = obs, action, log_prob
        self.rewards[t], self.values[t], self.next_values[t] = reward, value, next_value
        self.terminated[t], self.dones[t] = terminated, done
        self.step += 1

    def compute_advantages(self, gamma: float, lam: float) -> None:
        if self.step != self.T:
            raise RuntimeError(f"buffer holds {self.step}/{self.T} steps")
        self.advantages, self.returns = compute_gae(
            self.rewards, self.values, self.next_values, self.terminated, self.dones, gamma, lam
        )

    def minibatches(self, num_minibatches: int, generator: torch.Generator | None = None) -> Iterator[dict]:
        """Shuffle all T*E samples and yield num_minibatches disjoint batches that cover every sample once."""
        if self.advantages is None:
            raise RuntimeError("call compute_advantages() first")
        n = self.T * self.E
        flat = {
            "obs": self.obs.reshape(n, -1),
            "actions": self.actions.reshape(n, -1),
            "log_probs": self.log_probs.reshape(n),
            "values": self.values.reshape(n),
            "advantages": self.advantages.reshape(n),
            "returns": self.returns.reshape(n),
        }
        for idx in torch.randperm(n, generator=generator).chunk(num_minibatches):
            yield {k: v[idx] for k, v in flat.items()}

    def reset(self) -> None:
        self.step = 0
        self.advantages = self.returns = None
