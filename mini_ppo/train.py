"""Train mini PPO on a Gymnasium continuous-control task (docs/THEORY_NOTES.md §14).

Usage:
    uv run python -m mini_ppo.train --run-name baseline_s1
    uv run python -m mini_ppo.train --run-name gamma09 --set gamma=0.9 --set seed=2

Writes runs/<run-name>/{config.yaml, progress.csv, checkpoint.pt}.
Environments are stepped one by one without Gymnasium's auto-reset, so the true final
observation of an episode is always available for V(s'_t) (see buffer.py).
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import yaml

from mini_ppo.buffer import RolloutBuffer
from mini_ppo.networks import Critic, GaussianActor
from mini_ppo.normalize import RewardNormalizer
from mini_ppo.ppo import PPO, PPOConfig

DEFAULT_CONFIG = Path(__file__).with_name("config.yaml")


def load_config(path: Path, overrides: list[str]) -> dict:
    """Read YAML, then apply dotted overrides such as 'ppo.clip=0.5' (values parsed as YAML)."""
    cfg = yaml.safe_load(path.read_text())
    for item in overrides:
        key, _, raw = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown config key: {key}")
        node[leaf] = yaml.safe_load(raw)
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_agent(cfg: dict, obs_dim: int, act_dim: int) -> tuple[GaussianActor, Critic]:
    hidden = tuple(cfg["hidden"])
    return GaussianActor(obs_dim, act_dim, hidden, cfg["init_log_std"]), Critic(obs_dim, hidden)


def train(cfg: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    (out_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    seed_everything(cfg["seed"])

    E, T = cfg["num_envs"], cfg["num_steps"]
    envs = [gym.make(cfg["env_id"]) for _ in range(E)]
    low = torch.as_tensor(envs[0].action_space.low)
    high = torch.as_tensor(envs[0].action_space.high)
    obs_dim, act_dim = envs[0].observation_space.shape[0], envs[0].action_space.shape[0]
    obs = torch.as_tensor(np.stack([env.reset(seed=cfg["seed"] + i)[0] for i, env in enumerate(envs)]),
                          dtype=torch.float32)

    actor, critic = build_agent(cfg, obs_dim, act_dim)
    ppo = PPO(actor, critic, cfg["lr"], PPOConfig(**cfg["ppo"]))
    buffer = RolloutBuffer(T, E, obs_dim, act_dim)
    reward_norm = RewardNormalizer(E, cfg["gamma"]) if cfg["normalize_reward"] else None
    generator = torch.Generator().manual_seed(cfg["seed"])
    num_iterations = math.ceil(cfg["total_steps"] / (E * T))

    ep_return = torch.zeros(E)
    global_step, start = 0, time.time()
    with (out_dir / "progress.csv").open("w", newline="") as f:
        writer = None
        for it in range(num_iterations):
            lr = cfg["lr"] * (1 - it / num_iterations) if cfg["anneal_lr"] else cfg["lr"]
            ppo.set_lr(lr)
            finished: list[float] = []

            # 1) Rollout with the current policy
            for _ in range(T):
                with torch.no_grad():
                    action, log_prob = actor.act(obs)
                    value = critic(obs)
                next_obs = torch.zeros(E, obs_dim)
                reward = torch.zeros(E)
                terminated = torch.zeros(E, dtype=torch.bool)
                done = torch.zeros(E, dtype=torch.bool)
                reset_obs = obs.clone()
                for i, env in enumerate(envs):
                    # the env only accepts actions inside its box; the buffer keeps the raw sample
                    o, r, term, trunc, _ = env.step(action[i].clamp(low, high).numpy())
                    next_obs[i] = torch.as_tensor(o)
                    reward[i] = float(r)
                    terminated[i] = term or (trunc and not cfg["truncation_bootstrap"])
                    done[i] = term or trunc
                    ep_return[i] += float(r)
                    if done[i]:
                        finished.append(ep_return[i].item())
                        ep_return[i] = 0.0
                        reset_obs[i] = torch.as_tensor(env.reset()[0])
                    else:
                        reset_obs[i] = next_obs[i]
                learn_reward = reward_norm(reward, terminated) if reward_norm else reward  # logs keep raw reward
                with torch.no_grad():
                    next_value = critic(next_obs)  # V(s'_t) of the TRUE next state, before any reset
                buffer.add(obs, action, log_prob, learn_reward, value, next_value, terminated, done)
                obs = reset_obs
                global_step += E

            # 2) Advantages, 3) PPO update
            buffer.compute_advantages(cfg["gamma"], cfg["lam"])
            stats = ppo.update(buffer, generator)
            buffer.reset()

            row = {
                "iteration": it,
                "global_step": global_step,
                "episodes": len(finished),
                "episode_return": float(np.mean(finished)) if finished else float("nan"),
                "lr": lr,
                **stats,
                "std": actor.log_std.exp().mean().item(),
                "time_s": time.time() - start,
            }
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(f"it {it:4d} step {global_step:7d} return {row['episode_return']:8.1f} "
                  f"kl {stats['approx_kl']:.4f} clip {stats['clip_fraction']:.3f} "
                  f"ev {stats['explained_variance']:.2f}", flush=True)

    ckpt = out_dir / "checkpoint.pt"
    torch.save({"actor": actor.state_dict(), "critic": critic.state_dict(), "config": copy.deepcopy(cfg),
                "obs_dim": obs_dim, "act_dim": act_dim, "global_step": global_step}, ckpt)
    for env in envs:
        env.close()
    return ckpt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    cfg = load_config(args.config, args.overrides)
    print(f"saved {train(cfg, args.runs_dir / args.run_name)}")


if __name__ == "__main__":
    main()
