"""Evaluate trained mini PPO checkpoints with the deterministic policy (the Gaussian mean).

Every run gets the same episode seeds, so differences come from the policy, not from the start states.
Training returns in progress.csv come from the stochastic policy on different episodes.

Usage:
    uv run python -m mini_ppo.evaluate runs/rewnorm_s1 runs/trunc_off_s1 --out results/processed/mini_ppo_eval.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

from mini_ppo.networks import GaussianActor


def evaluate(checkpoint: Path, episodes: int = 20, first_seed: int = 10_000) -> list[float]:
    ckpt = torch.load(checkpoint, weights_only=True)
    cfg = ckpt["config"]
    actor = GaussianActor(ckpt["obs_dim"], ckpt["act_dim"], tuple(cfg["hidden"]), cfg["init_log_std"])
    actor.load_state_dict(ckpt["actor"])
    env = gym.make(cfg["env_id"])
    low = torch.as_tensor(env.action_space.low)
    high = torch.as_tensor(env.action_space.high)
    returns = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=first_seed + episode)
        total, done = 0.0, False
        while not done:
            with torch.no_grad():
                action, _ = actor.act(torch.as_tensor(obs, dtype=torch.float32), deterministic=True)
            obs, reward, term, trunc, _ = env.step(action.clamp(low, high).numpy())
            total += float(reward)
            done = term or trunc
        returns.append(total)
    env.close()
    return returns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for run in args.runs:
        returns = evaluate(run / "checkpoint.pt", args.episodes)
        rows.append({"run": run.name, "episodes": len(returns),
                     "return_mean": float(np.mean(returns)), "return_std": float(np.std(returns))})
        print(rows[-1], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
