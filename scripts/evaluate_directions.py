"""Does a policy walk at all, and in which directions?

Commands a fixed planar velocity in 8 directions (body frame, no turning, no pushes, no latency) and measures
the velocity actually reached along the command, averaged over robots and over seconds 2-5 after the reset.
"response" is that velocity divided by the commanded speed: 1 is perfect tracking, 0 is standing still.
Robots count only until their first fall.

Run inside the Isaac Lab environment:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/evaluate_directions.py --out directions.csv RUN_DIR [RUN_DIR ...]
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import set_hydra_args
from isaaclab_rl.rsl_rl import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robust_quadruped_rl import config as experiment  # noqa: E402
from robust_quadruped_rl.environments.delayed_env import DelayedObsEnv  # noqa: E402


def rollout(env, policy, seed: int, command: tuple[float, float]) -> dict[str, float]:
    base = env.unwrapped
    ranges = base.command_manager.get_term("base_velocity").cfg.ranges
    ranges.lin_vel_x, ranges.lin_vel_y = (command[0],) * 2, (command[1],) * 2
    obs = env.restart((0, 0), seed)
    robot = base.scene["robot"]
    target = torch.tensor(command, device=base.device)
    speed = target.norm()
    alive = torch.ones(env.num_envs, dtype=torch.bool, device=base.device)
    along, count = (torch.zeros(env.num_envs, device=base.device) for _ in range(2))
    fell = torch.zeros_like(alive)
    first, last = round(2.0 / base.step_dt), round(5.0 / base.step_dt)
    for t in range(last):
        if t >= first:
            along += alive * (robot.data.root_lin_vel_b.torch[:, :2] @ target) / speed
            count += alive
        obs, _, dones, _ = env.step(policy(obs))
        fell |= alive & base.termination_manager.terminated
        alive &= ~dones.bool()
    seen = count > 0
    reached = (along[seen] / count[seen]).mean().item()
    return {"reached_mps": reached, "response": reached / speed.item(), "fall_rate": fell.float().mean().item()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--checkpoint", default="model_299.pt")
    parser.add_argument("--task", default="Isaac-Velocity-Flat-UnitreeGo2")
    parser.add_argument("--num_envs", type=int, default=256)
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--speed", type=float, default=0.8)
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    set_hydra_args([])

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=False)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.events.push_robot = None
    cmd = env_cfg.commands.base_velocity
    cmd.heading_command, cmd.rel_heading_envs, cmd.rel_standing_envs = False, 0.0, 0.0
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.ranges.ang_vel_z = (0.0, 0.0)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with launch_simulation(env_cfg, args), args.out.open("w", newline="") as f:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["critic"]}  # as in train.py
        env = DelayedObsEnv(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        for run in args.runs:
            config = experiment.load(run / "config.yaml")
            env.action_history, env.obs_history = config["action_history"], config["obs_history"]
            env.restart((0, 0), args.seed)
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(str(run / args.checkpoint))
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            for angle in range(0, 360, 45):  # 0 = forward, 90 = left
                command = (args.speed * math.cos(math.radians(angle)), args.speed * math.sin(math.radians(angle)))
                with torch.inference_mode():
                    row = rollout(env, policy, args.seed, command)
                row = {"run": run.name, "checkpoint": args.checkpoint, "angle_deg": angle, "speed_cmd": args.speed} | row
                print("DIRECTION", row, flush=True)
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
        env.close()


if __name__ == "__main__":
    main()
