"""Evaluate RSL-RL checkpoints on identical episodes, separately from training.

Every checkpoint gets the same seed, the same number of robots, and exactly one episode per robot.
The policy is deterministic; the environment keeps its training randomization and observation noise.

Run inside the Isaac Lab environment:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/evaluate_checkpoints.py --out eval.csv RUN_DIR [RUN_DIR ...]
"""

import argparse
import csv
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import set_hydra_args
from isaaclab_rl.rsl_rl import (
    RslRlVecEnvWrapper,
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config


def evaluate(env: RslRlVecEnvWrapper, policy, seed: int) -> dict[str, float]:
    base = env.unwrapped
    base.reset(seed=seed)
    obs = env.get_observations()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=base.device)
    fell = torch.zeros_like(alive)
    ret, length, err_xy, err_yaw = (torch.zeros(env.num_envs, device=base.device) for _ in range(4))
    robot = base.scene["robot"]

    for _ in range(base.max_episode_length + 1):
        # Read the state before stepping: a finished robot is reset inside step().
        command = base.command_manager.get_command("base_velocity")
        err_xy += alive * (command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2]).norm(dim=-1)
        err_yaw += alive * (command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2]).abs()
        obs, reward, dones, _ = env.step(policy(obs))
        ret += alive * reward
        length += alive
        fell |= alive & base.termination_manager.terminated
        alive &= ~dones.bool()
        if not alive.any():
            break
    assert not alive.any(), "some episodes did not finish"

    return {
        "episodes": env.num_envs,
        "return_mean": ret.mean().item(),
        "return_std": ret.std().item(),
        "fall_rate": fell.float().mean().item(),
        "episode_length": length.mean().item(),
        "vel_error_xy": (err_xy / length).mean().item(),
        "vel_error_yaw": (err_yaw / length).mean().item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path, help="run directories containing the checkpoint")
    parser.add_argument("--checkpoint", default="model_299.pt")
    parser.add_argument("--task", default="Isaac-Velocity-Flat-UnitreeGo2")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    set_hydra_args([])

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=False)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    rows = []
    with launch_simulation(env_cfg, args):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = gym.make(args.task, cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        runner = create_rsl_rl_runner(env, agent_cfg)
        for run in args.runs:
            runner.load(str(run / args.checkpoint))
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            with torch.inference_mode():
                row = {"run": run.name, "checkpoint": args.checkpoint, "eval_seed": args.seed}
                row |= evaluate(env, policy, args.seed)
            print("EVAL", row, flush=True)
            rows.append(row)
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
