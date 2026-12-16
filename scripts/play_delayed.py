"""Watch a trained Go2 policy in the 3D viewer with a given observation latency.

Uses the same environment and latency wrapper as evaluate_checkpoints.py, so what you see matches
the evaluation numbers. Green arrow: commanded velocity. Blue arrow: actual base velocity.

Run inside the Isaac Lab environment:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/play_delayed.py \
        <repo>/logs/latency/baseline_s42 --delay_ms 40 --viz newton
"""

import argparse
import sys
import time
from pathlib import Path

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.entrypoints.common import set_hydra_args
from isaaclab_rl.rsl_rl import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robust_quadruped_rl.environments.delayed_env import DelayedObsEnv  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path, help="run directory containing the checkpoint")
    parser.add_argument("--checkpoint", default="model_299.pt")
    parser.add_argument("--task", default="Isaac-Velocity-Flat-UnitreeGo2")
    parser.add_argument("--delay_ms", type=int, default=0, help="must be a multiple of the 20 ms control period")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--duration", type=float, default=120.0, help="seconds of simulated time before exiting")
    parser.add_argument("--seed", type=int, default=1000)
    add_launcher_args(parser)
    args = parser.parse_args()
    set_hydra_args([])

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    with launch_simulation(env_cfg, args):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = DelayedObsEnv(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        step_ms = env.unwrapped.step_dt * 1000
        if args.delay_ms % round(step_ms):
            raise ValueError(f"--delay_ms must be a multiple of {step_ms:.0f} ms")
        delay_steps = round(args.delay_ms / step_ms)
        runner = create_rsl_rl_runner(env, agent_cfg)
        runner.load(str(args.run / args.checkpoint))
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        print(f"PLAY {args.run.name} delay={args.delay_ms} ms ({delay_steps} control steps)", flush=True)

        obs = env.restart((delay_steps, delay_steps), args.seed)
        falls = 0
        for _ in range(int(args.duration / env.unwrapped.step_dt)):
            start = time.time()
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs))
            falls += int(env.unwrapped.termination_manager.terminated.sum())
            time.sleep(max(0.0, env.unwrapped.step_dt - (time.time() - start)))  # real-time pacing
        print(f"PLAY done: {falls} falls among {args.num_envs} robots in {args.duration:.0f} s", flush=True)
        env.close()


if __name__ == "__main__":
    main()
