"""Train the Go2 policy with RSL-RL under the observation latency given in a config file.

Run inside the Isaac Lab environment:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/train.py --config <repo>/configs/baseline.yaml --seed 42
"""

import argparse
import shutil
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

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from robust_quadruped_rl import config as experiment  # noqa: E402
from robust_quadruped_rl.environments.delayed_env import DelayedObsEnv  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max_iterations", type=int, help="override the config, for smoke tests")
    parser.add_argument("--log_root", type=Path, default=REPO / "logs/latency")
    add_launcher_args(parser)
    args = parser.parse_args()
    set_hydra_args([])
    config = experiment.load(args.config)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    env_cfg, agent_cfg = resolve_task_config(config["task"], "rsl_rl_cfg_entry_point")
    env_cfg.scene.num_envs = config["num_envs"]
    experiment.apply_env_overrides(env_cfg, config)
    env_cfg.seed = agent_cfg.seed = args.seed
    agent_cfg.max_iterations = args.max_iterations or config["max_iterations"]
    agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    log_dir = args.log_root / f"{args.config.stem}_s{args.seed}"
    log_dir.mkdir(parents=True)  # refuses to overwrite an earlier run
    shutil.copy(args.config, log_dir / "config.yaml")
    with launch_simulation(env_cfg, args):
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        env = DelayedObsEnv(
            gym.make(config["task"], cfg=env_cfg),
            config["delay_steps"],
            agent_cfg.clip_actions,
            action_history=config["action_history"],
            obs_history=config["obs_history"],
        )
        runner = create_rsl_rl_runner(env, agent_cfg, log_dir=str(log_dir))
        start = time.time()
        runner.learn(agent_cfg.max_iterations, init_at_random_ep_len=True)
        print(f"Training time: {time.time() - start:.1f} seconds")
        env.close()


if __name__ == "__main__":
    main()
