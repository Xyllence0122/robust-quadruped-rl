"""BT1: how long does a policy keep walking after its sensor readings freeze?

Each robot walks with a fixed velocity command. At a random step between --freeze_from and --freeze_to
(after the gait has settled), the chosen sensor groups stop updating and the policy keeps receiving
their last value. The velocity command and the previous action stay current. One row per robot:
the time from the freeze to the fall, or censored at --horizon_s. Random pushes are turned off so
that only the freeze can cause a fall. Gait statistics are measured in the second before the freeze.

Run inside the Isaac Lab environment:
    cd ~/IsaacLab && uv run --no-sync python <repo>/scripts/evaluate_freeze.py --out freeze.csv RUN_DIR [RUN_DIR ...]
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
from isaaclab_rl.rsl_rl import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from robust_quadruped_rl import config as experiment  # noqa: E402
from robust_quadruped_rl.environments.delayed_env import Corruption, DelayedObsEnv  # noqa: E402

GROUPS = {"none": (), "all": ("imu", "joints"), "imu": ("imu",), "joints": ("joints",)}
FEET = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]


def to_torch(x):
    return x.torch if hasattr(x, "torch") else x


def rollout(env, policy, seed, speed, groups, args) -> list[dict]:
    base = env.unwrapped
    dt = base.step_dt
    term = base.command_manager.get_term("base_velocity")
    term.cfg.ranges.lin_vel_x = (speed, speed)
    gen = torch.Generator(device=base.device).manual_seed(seed)
    freeze_from, freeze_to = round(args.freeze_from / dt), round(args.freeze_to / dt)
    freeze_step = torch.randint(freeze_from, freeze_to + 1, (env.num_envs,), generator=gen, device=base.device)
    obs = env.restart((args.delay_steps, args.delay_steps), seed, Corruption(freeze_groups=GROUPS[groups], freeze_step=freeze_step))

    robot, contact = base.scene["robot"], base.scene["contact_forces"]
    feet = [robot.body_names.index(f) for f in FEET]
    feet_c = [contact.body_names.index(f) for f in FEET]
    n = env.num_envs
    zeros = lambda: torch.zeros(n, device=base.device)  # noqa: E731
    alive = torch.ones(n, dtype=torch.bool, device=base.device)
    fall_step = torch.full((n,), -1, dtype=torch.long, device=base.device)
    speed_sum, height_sum, width_sum, touchdowns, window = zeros(), zeros(), zeros(), zeros(), zeros()
    prev_contact = None
    window_steps = round(1.0 / dt)
    horizon_steps = round(args.horizon_s / dt)
    for t in range(freeze_to + round(args.horizon_s / dt)):
        in_window = alive & (t >= freeze_step - window_steps) & (t < freeze_step)
        vel = to_torch(robot.data.root_lin_vel_b)
        pos = to_torch(robot.data.body_pos_w)[:, feet]
        root = to_torch(robot.data.root_pos_w)
        quat = to_torch(robot.data.root_quat_w)  # w, x, y, z
        yaw = torch.atan2(2 * (quat[:, 0] * quat[:, 3] + quat[:, 1] * quat[:, 2]), 1 - 2 * (quat[:, 2] ** 2 + quat[:, 3] ** 2))
        rel = pos[..., :2] - root[:, None, :2]
        lateral = -torch.sin(yaw)[:, None] * rel[..., 0] + torch.cos(yaw)[:, None] * rel[..., 1]
        force = to_torch(contact.data.net_forces_w)[:, feet_c].norm(dim=-1)
        in_contact = force > 1.0
        if prev_contact is not None:
            touchdowns += in_window * (in_contact & ~prev_contact).sum(-1)
        prev_contact = in_contact
        speed_sum += in_window * vel[:, 0]
        height_sum += in_window * root[:, 2]
        width_sum += in_window * ((lateral[:, 0] - lateral[:, 1]).abs() + (lateral[:, 2] - lateral[:, 3]).abs()) / 2
        window += in_window

        obs, _, dones, _ = env.step(policy(obs))
        fell = alive & base.termination_manager.terminated
        fall_step[fell] = t
        alive &= ~dones.bool()

    rows = []
    for i in range(n):
        f, fs, w = int(freeze_step[i]), int(fall_step[i]), max(float(window[i]), 1.0)
        before = fs >= 0 and fs < f
        if fs - f + 1 > horizon_steps:  # rollouts last until the latest freeze plus the horizon
            fs = -1
        rows.append({
            "env": i,
            "eval_seed": seed,
            "speed_cmd": speed,
            "frozen": groups,
            "delay_steps": args.delay_steps,
            "freeze_s": round(f * dt, 3),
            "fell_before_freeze": before,
            "event": fs >= f,
            "time_s": round((fs - f + 1) * dt, 3) if fs >= f else (None if before else args.horizon_s),
            "speed_before": float(speed_sum[i]) / w,
            "height_before": float(height_sum[i]) / w,
            "stance_width_before": float(width_sum[i]) / w,
            "touchdown_hz_before": float(touchdowns[i]) / w / dt,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--checkpoint", default="model_299.pt")
    parser.add_argument("--task", default="Isaac-Velocity-Flat-UnitreeGo2")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2000])
    parser.add_argument("--speeds", type=float, nargs="+", default=[0.0, 0.5, 1.0])
    parser.add_argument("--frozen", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    parser.add_argument("--delay_steps", type=int, default=0)
    parser.add_argument("--freeze_from", type=float, default=3.0, help="seconds after reset")
    parser.add_argument("--freeze_to", type=float, default=5.0)
    parser.add_argument("--horizon_s", type=float, default=5.0, help="censoring time after the freeze")
    parser.add_argument("--out", type=Path, required=True)
    add_launcher_args(parser)
    args = parser.parse_args()
    set_hydra_args([])

    env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=False)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seeds[0]
    env_cfg.events.push_robot = None
    cmd = env_cfg.commands.base_velocity
    cmd.heading_command, cmd.rel_heading_envs, cmd.rel_standing_envs = False, 0.0, 0.0
    cmd.resampling_time_range = (1e6, 1e6)
    cmd.ranges.lin_vel_y, cmd.ranges.ang_vel_z = (0.0, 0.0), (0.0, 0.0)
    assert args.freeze_to + args.horizon_s < env_cfg.episode_length_s

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with launch_simulation(env_cfg, args), args.out.open("w", newline="") as f:
        agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
        agent_cfg.obs_groups = {"actor": ["policy"], "critic": ["critic"]}  # as in train.py
        env = DelayedObsEnv(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
        writer = None
        for run in args.runs:
            config = experiment.load(run / "config.yaml")
            env.action_history, env.obs_history = config["action_history"], config["obs_history"]
            env.restart((0, 0), args.seeds[0])
            runner = create_rsl_rl_runner(env, agent_cfg)
            runner.load(str(run / args.checkpoint))
            policy = runner.get_inference_policy(device=env.unwrapped.device)
            for speed in args.speeds:
                for groups in args.frozen:
                    for seed in args.seeds:
                        with torch.inference_mode():
                            rows = rollout(env, policy, seed, speed, groups, args)
                        for row in rows:
                            row = {"run": run.name, "checkpoint": args.checkpoint} | row
                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=row)
                                writer.writeheader()
                            writer.writerow(row)
                        f.flush()
                        fell = sum(r["event"] for r in rows)
                        print(f"FREEZE {run.name} v={speed} frozen={groups} fell_after={fell}/{len(rows)}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
