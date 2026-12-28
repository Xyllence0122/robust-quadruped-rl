"""Evaluate RSL-RL checkpoints on identical episodes, separately from training.

Every checkpoint gets the same seeds, the same number of robots, and exactly one episode per robot.
The policy is deterministic; the environment keeps its training randomization and observation noise.
--delay_steps delays the sensor readings, but not the velocity command or the previous action,
which the controller already knows. --noise_scales adds noise in units of the official noise range,
--dropouts loses each sensor group's reading with that probability per step (the last one is kept).
Each run's config.yaml sets its action and observation history; --no_obs_noise turns the official noise off.

Run inside the Isaac Lab environment:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/evaluate_checkpoints.py --out eval.csv RUN_DIR [RUN_DIR ...]
"""

import argparse
import csv
import sys
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import set_hydra_args
from isaaclab_rl.rsl_rl import (
    check_rsl_rl_version,
    create_rsl_rl_runner,
    handle_deprecated_rsl_rl_cfg,
)
from isaaclab_tasks.utils import resolve_task_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robust_quadruped_rl import config as experiment  # noqa: E402
from robust_quadruped_rl.environments.delayed_env import Corruption, DelayedObsEnv  # noqa: E402

def evaluate(env: DelayedObsEnv, policy, seed: int, delay_steps: int, corruption: Corruption) -> dict[str, float]:
    base = env.unwrapped
    obs = env.restart((delay_steps, delay_steps), seed, corruption)
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=base.device)
    fell = torch.zeros_like(alive)
    ret, length, err_xy, err_yaw, power, torque_sq = (torch.zeros(env.num_envs, device=base.device) for _ in range(6))
    robot = base.scene["robot"]

    for _ in range(base.max_episode_length + 1):
        # Read the state before stepping: a finished robot is reset inside step().
        command = base.command_manager.get_command("base_velocity")
        err_xy += alive * (command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2]).norm(dim=-1)
        err_yaw += alive * (command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2]).abs()
        tau = robot.data.applied_torque.torch
        power += alive * (tau * robot.data.joint_vel.torch).abs().sum(-1)
        torque_sq += alive * tau.square().sum(-1)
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
        "mech_power_w": (power / length).mean().item(),  # mean sum over joints of |torque * joint velocity|
        "torque_sq": (torque_sq / length).mean().item(),  # mean sum over joints of torque^2 (Nm^2)
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path, help="run directories containing the checkpoint")
    parser.add_argument("--checkpoint", default="model_299.pt")
    parser.add_argument("--task", default="Isaac-Velocity-Flat-UnitreeGo2")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[1000])
    parser.add_argument("--delay_steps", type=int, nargs="+", default=[0])
    parser.add_argument("--noise_scales", type=float, nargs="+", default=[0.0])
    parser.add_argument("--dropouts", type=float, nargs="+", default=[0.0])
    parser.add_argument("--no_obs_noise", action="store_true", help="turn the official observation noise off")
    parser.add_argument("--no_push", action="store_true", help="turn the random pushes off")
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    set_hydra_args([])

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=False)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seeds[0]
    env_cfg.observations.policy.enable_corruption = not args.no_obs_noise
    if args.no_push:
        env_cfg.events.push_robot = None
    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with launch_simulation(env_cfg, args), args.out.open("w", newline="") as f:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["critic"]}  # as in train.py
        env = gym.make(args.task, cfg=env_cfg)
        env = DelayedObsEnv(env, clip_actions=agent_cfg.clip_actions)
        for run in args.runs:
            config = experiment.load(run / "config.yaml")
            env.action_history, env.obs_history = config["action_history"], config["obs_history"]
            env.restart((0, 0), args.seeds[0])  # rebuild the observation with this run's history length
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(str(run / args.checkpoint))
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            for delay_steps in args.delay_steps:
                for noise_scale in args.noise_scales:
                    for dropout in args.dropouts:
                        corruption = Corruption(noise_scale=noise_scale, dropout=dropout)
                        for seed in args.seeds:
                            row = {
                                "run": run.name,
                                "checkpoint": args.checkpoint,
                                "eval_seed": seed,
                                "obs_noise": not args.no_obs_noise,
                                "push": not args.no_push,
                                "delay_steps": delay_steps,
                                "delay_ms": round(delay_steps * env.unwrapped.step_dt * 1000),
                                "noise_scale": noise_scale,
                                "dropout": dropout,
                            }
                            with torch.inference_mode():
                                row |= evaluate(env, policy, seed, delay_steps, corruption)
                            print("EVAL", row, flush=True)
                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=row)
                                writer.writeheader()
                            writer.writerow(row)
                            f.flush()  # keep finished rows if a later run fails
        env.close()


if __name__ == "__main__":
    main()
