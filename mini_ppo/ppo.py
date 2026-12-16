"""PPO update (docs/THEORY_NOTES.md §11-§14).

Formulas were checked line by line against CleanRL's ppo_continuous_action.py:
per-minibatch advantage normalization, clipped surrogate, optional clipped value loss with
the 0.5 factor, entropy bonus, global gradient-norm clipping, approx_kl = E[(r - 1) - log r].
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from mini_ppo.buffer import RolloutBuffer
from mini_ppo.networks import Critic, GaussianActor


def clipped_surrogate_loss(ratio: torch.Tensor, adv: torch.Tensor, clip: float) -> torch.Tensor:
    """-E[min(r*A, clip(r, 1-eps, 1+eps)*A)], written as max of the negatives (as in CleanRL)."""
    return torch.max(-adv * ratio, -adv * ratio.clamp(1 - clip, 1 + clip)).mean()


def value_loss(new_v: torch.Tensor, old_v: torch.Tensor, returns: torch.Tensor, clip: float | None) -> torch.Tensor:
    """0.5 * E[(V - R)^2]; with clip, the pessimistic max over the clipped and unclipped errors."""
    unclipped = (new_v - returns) ** 2
    if clip is None:
        return 0.5 * unclipped.mean()
    clipped = (old_v + (new_v - old_v).clamp(-clip, clip) - returns) ** 2
    return 0.5 * torch.max(unclipped, clipped).mean()


@dataclass
class PPOConfig:
    clip: float = 0.2
    clip_value_loss: bool = True
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    epochs: int = 10
    num_minibatches: int = 32
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True


class PPO:
    def __init__(self, actor: GaussianActor, critic: Critic, lr: float, cfg: PPOConfig):
        self.actor, self.critic, self.cfg = actor, critic, cfg
        self.params = list(actor.parameters()) + list(critic.parameters())
        self.optimizer = torch.optim.Adam(self.params, lr=lr, eps=1e-5)

    def set_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def update(self, buffer: RolloutBuffer, generator: torch.Generator | None = None) -> dict[str, float]:
        cfg = self.cfg
        stats: dict[str, list[float]] = {k: [] for k in ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")}
        for _ in range(cfg.epochs):
            for mb in buffer.minibatches(cfg.num_minibatches, generator):
                new_logp, entropy = self.actor.evaluate(mb["obs"], mb["actions"])
                log_ratio = new_logp - mb["log_probs"]
                ratio = log_ratio.exp()
                adv = mb["advantages"]
                if cfg.normalize_advantages:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                pg_loss = clipped_surrogate_loss(ratio, adv, cfg.clip)
                v_loss = value_loss(self.critic(mb["obs"]), mb["values"], mb["returns"],
                                    cfg.clip if cfg.clip_value_loss else None)
                ent = entropy.mean()
                loss = pg_loss + cfg.value_coef * v_loss - cfg.entropy_coef * ent

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, cfg.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    stats["policy_loss"].append(pg_loss.item())
                    stats["value_loss"].append(v_loss.item())
                    stats["entropy"].append(ent.item())
                    stats["approx_kl"].append(((ratio - 1) - log_ratio).mean().item())
                    stats["clip_fraction"].append(((ratio - 1).abs() > cfg.clip).float().mean().item())

        out = {k: sum(v) / len(v) for k, v in stats.items()}
        y, pred = buffer.returns.flatten(), buffer.values.flatten()
        var_y = y.var().item()
        out["explained_variance"] = float("nan") if var_y == 0 else 1 - (y - pred).var().item() / var_y
        return out
