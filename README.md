# Robust Quadruped Locomotion under Observation Corruptions

> **Status: work in progress.** The environment setup and a from-scratch PPO study are underway.
> No robustness results have been produced yet. This README separates what is **done** from what is **planned**.

## Overview

Legged robots trained with reinforcement learning in simulation typically receive clean, perfectly synchronized
sensor readings. On real hardware, observations arrive **late**, are **noisy**, and are sometimes **missing**.

This project studies how much these observation corruptions degrade a PPO locomotion policy for the
**Unitree Go2** quadruped, and whether randomizing the corruptions during training makes the policy more robust
to corruption conditions it has not seen.

### Research question

> How strongly do **observation latency**, **sensor noise**, and **partial observation dropout** affect a
> PPO-trained quadruped velocity-tracking policy, and does **corruption randomization during training**
> improve stability under unseen corruption conditions?

The first stage of this project is a careful, reproducible **baseline study and reproduction**.
It does not propose a new algorithm.

## Approach

```mermaid
flowchart LR
    S[Isaac Lab simulator<br/>Unitree Go2, Newton physics] -->|clean proprioception| C[Observation corruption<br/>latency / noise / dropout]
    C -->|corrupted obs| A[Actor<br/>PPO policy]
    S -->|clean obs| V[Critic<br/>training only]
    A -->|12 joint position targets| S
```

Corruptions are applied to the **actor's observations only**. The critic is used only during training,
so it keeps clean observations (an asymmetric actor-critic). This is a documented deviation from the official
configuration, where the actor and critic share one observation group.

### Corruption types (planned)

| Corruption | Model | Evaluation levels |
|---|---|---|
| Latency | FIFO buffer delaying observations by *k* control steps | *k* = 0, 1, 2, 4, 8 (0 / 20 / 40 / 80 / 160 ms at the 50 Hz control rate) |
| Sensor noise | Gaussian noise on normalized observations, scaled per observation group | clean / low / medium / high |
| Dropout | Group-wise sensor loss (e.g. joint velocities, angular velocity) and element-wise loss | *p* = 0%, 5%, 10%, 20%, 30% |

### Methods compared (planned)

| Method | Training observations |
|---|---|
| **A. Clean PPO** | Uncorrupted observations |
| **B. Corruption-randomized PPO** | Random latency, noise, and dropout sampled from ranges defined in config files |
| C. History-based policy *(optional extension)* | Stacked observation history or a recurrent policy |

Every method is evaluated on the same grid of corruption conditions with **at least 3 random seeds**.
Robustness is judged by velocity-tracking error, fall rate, and episode length, not by reward alone.

## Progress

| Stage | Status |
|---|---|
| Environment audit and official compatibility check | ✅ Done ([`docs/ENVIRONMENT_AUDIT.md`](docs/ENVIRONMENT_AUDIT.md)) |
| Isaac Lab 3.0.0 install and Go2 training smoke test | ✅ Done (see measurements below) |
| RL theory notes, from MDP to PPO | ✅ Done ([`docs/THEORY_NOTES.md`](docs/THEORY_NOTES.md)) |
| From-scratch PPO (`mini_ppo/`) on Pendulum-v1 | 🚧 In progress: actor and critic networks with tests done |
| Literature survey | ⏳ Planned |
| Official Go2 baseline reproduction | ⏳ Planned |
| Observation corruption framework and unit tests | ⏳ Planned |
| Multi-seed experiments (Methods A and B) | ⏳ Planned |
| Report | ⏳ Planned |

## Setup

### Verified environment

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA RTX 4060 Laptop GPU (8 GB) |
| Isaac Lab | 3.0.0 (tag `v3.0.0`), Newton physics backend, Isaac Sim **not** required |
| PyTorch (Isaac Lab env) | 2.11.0 + CUDA 13.0 |
| RSL-RL | 5.5.1 |
| Python | 3.12 |

### Measured smoke test

`Isaac-Velocity-Flat-UnitreeGo2`, headless, 5 PPO iterations:

| Parallel envs | Peak GPU memory | Time per iteration |
|---|---|---|
| 4096 (official default) | 888 MiB | ~0.68 s |

The full official flat-terrain configuration therefore fits comfortably on an 8 GB laptop GPU.

### Install

This repository (the from-scratch PPO study, CPU-only PyTorch):

```bash
git clone https://github.com/Xyllence0122/robust-quadruped-rl.git
cd robust-quadruped-rl
uv sync --extra mini
uv run pytest mini_ppo/tests -v
```

Isaac Lab is installed separately, following the [official installation guide](https://docs.nvidia.com/isaaclab/isaac-lab/installation):

```bash
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
cd IsaacLab
uv run isaaclab train --rl_library rsl_rl --task Isaac-Velocity-Flat-UnitreeGo2 \
    --num_envs 64 --max_iterations 3 --seed 42
```

## Repository structure

```text
robust-quadruped-rl/
├── mini_ppo/               # From-scratch PPO for learning (networks, GAE buffer, PPO update, tests)
├── robust_quadruped_rl/    # Corruption modules, environment wrappers, evaluation (planned)
├── configs/                # Training and evaluation configs (planned)
├── scripts/                # Train, evaluate, and plot scripts (planned)
├── tests/                  # Unit tests for the corruption framework (planned)
├── docs/                   # Environment audit, theory notes, troubleshooting log
├── report/                 # Research report (planned)
└── results/                # Raw logs and generated figures (not committed)
```

## Reproducibility principles

- Every figure is regenerated from raw logs by a script.
- Experiments use fixed seeds; all seeds are reported, including failed runs.
- Checkpoints, videos, and raw logs are excluded from Git.
- Software versions and hardware are recorded for every experiment.
- Negative results are reported as they are.

## Limitations

- Simulation only. No sim-to-real deployment on a physical robot is part of this project.
- Only flat-terrain velocity tracking is planned at this stage.
- The corruption models are simplified approximations of real sensor behavior.

## Acknowledgements

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab): simulation framework and the official Unitree Go2 locomotion task.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl): PPO implementation used for the quadruped experiments.
- [CleanRL](https://github.com/vwxyzjn/cleanrl): reference for checking the from-scratch PPO implementation.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017; Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016.
