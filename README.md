# Robust Quadruped Locomotion under Observation Corruptions

> **Status: work in progress.** A from-scratch PPO, a scaled-down reproduction of Rudin et al. (2021), and a first
> latency study are done. All results below are **preliminary** (few seeds, flat terrain only).
> This README separates what is **done** from what is **planned**.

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
    S[Isaac Lab simulator<br/>Unitree Go2, Newton physics] -->|proprioception + official noise| C[Observation corruption<br/>latency / noise / dropout]
    C -->|corrupted obs| A[Actor<br/>PPO policy]
    S -->|undelayed obs| V[Critic<br/>training only]
    A -->|12 joint position targets| S
```

Corruptions are applied to the **actor's observations only**. The critic is used only during training,
so it keeps uncorrupted observations (an asymmetric actor-critic). This is a documented deviation from the official
configuration, where the actor and critic share one observation group.

The official task adds uniform observation noise by default, and this project currently leaves it on for the actor and
the critic, in every method. "Without latency" therefore does not mean noise-free.

### Corruption types (planned)

| Corruption | Model | Evaluation levels |
|---|---|---|
| Latency | FIFO buffer delaying observations by *k* control steps | *k* = 0, 1, 2, 4, 8 (0 / 20 / 40 / 80 / 160 ms at the 50 Hz control rate) |
| Sensor noise | Gaussian noise on normalized observations, scaled per observation group | clean / low / medium / high |
| Dropout | Group-wise sensor loss (e.g. joint velocities, angular velocity) and element-wise loss | *p* = 0%, 5%, 10%, 20%, 30% |

### Methods compared (planned)

| Method | Training observations |
|---|---|
| **A. Baseline PPO** | Official observations: default uniform noise, no added corruption |
| **B. Corruption-randomized PPO** | Random latency, noise, and dropout sampled from ranges defined in config files |
| C. History-based policy *(optional extension)* | Stacked observation history or a recurrent policy |

Every method is evaluated on the same grid of corruption conditions with **at least 3 random seeds**.
Robustness is judged by velocity-tracking error, fall rate, and episode length, not by reward alone.

## Progress

| Stage | Status |
|---|---|
| Environment audit and official compatibility check | Done ([`docs/ENVIRONMENT_AUDIT.md`](docs/ENVIRONMENT_AUDIT.md)) |
| Isaac Lab 3.0.0 install and Go2 training smoke test | Done (see measurements below) |
| RL theory notes, from MDP to PPO | Done ([`docs/THEORY_NOTES.md`](docs/THEORY_NOTES.md)) |
| From-scratch PPO (`mini_ppo/`) on Pendulum-v1 | In progress: networks, GAE buffer, PPO update, training loop, reward normalization, 31 tests done; evaluation script and ablations next |
| Scaled-down reproduction of Rudin et al. (2021): number of parallel robots | Done, first pass (1 training seed) |
| Official Go2 flat baseline (3 seeds) | Trained; documentation of observations, actions, and rewards still to write |
| Observation corruption framework | In progress: latency done (FIFO buffer, per-robot delay, reset handling, 11 tests); noise and dropout planned |
| Latency experiment: Method A vs. Method B (3 seeds) | Done, first pass |
| Literature survey | First pass done ([`docs/PAPER_NOTES.md`](docs/PAPER_NOTES.md)) |
| Report | Draft ([`report/REPORT.md`](report/REPORT.md)) |
| Missing experiments and how to run them | Listed ([`docs/EXPERIMENT_GAPS.md`](docs/EXPERIMENT_GAPS.md)) |
| Next topic: *Schrödinger's Dog: Walking on Borrowed Time* | Proposal only, no experiments yet ([proposal](docs/PROPOSAL.md), [experiment plan](docs/EXPERIMENT_PLAN.md), [related work](docs/RELATED_WORK.md)) |

## Preliminary results

Figures in `docs/figures/` are snapshots. The scripts named under each result regenerate them into `results/figures/`, but they need raw logs that are not in Git yet
(see E0 in [`docs/EXPERIMENT_GAPS.md`](docs/EXPERIMENT_GAPS.md)).

### From-scratch PPO on Pendulum-v1 (3 seeds, 300k steps)

| Setting | Mean episode return, last 10% of training |
|---|---|
| Raw rewards + value-loss clipping | −674 ± 208 |
| Raw rewards, no value-loss clipping | −882 ± 75 |
| **Reward normalization + value-loss clipping** (CleanRL's setting) | **−163 ± 4** |

With raw rewards (returns near −1000), the critic barely learns (explained variance below 0.3 for most of training).
Scaling rewards by the running standard deviation of the discounted return fixes it.
Reproduce: `uv run python -m mini_ppo.train --run-name rewnorm_s1`, then `uv run python -m mini_ppo.plot_curves default no_vclip rewnorm --out results/figures/mini_ppo_pendulum.png`.

![mini PPO learning curves on Pendulum-v1](docs/figures/mini_ppo_pendulum.png)

### Rudin et al. (2021), scaled down: fixed batch of 98,304 samples per update (1 training seed)

| Robots × steps per robot | Fall rate | Velocity error (m/s) | Training time |
|---|---|---|---|
| 512 × 192 | 9.5% | 0.157 | 8.5 min |
| 2,048 × 48 | 7.3% | 0.144 | 4.2 min |
| 4,096 × 24 (official) | 7.7% | 0.151 | 3.4 min |
| 8,192 × 12 | 18.2% | 0.382 | 3.1 min |
| 16,384 × 6 | 43.5% | 0.637 | 3.2 min |

More robots shorten training until each robot collects too few steps per rollout, after which the policy degrades.
Single training seed: treat as a first pass. Scripts: `scripts/run_parallelism_sweep.sh`, `scripts/plot_parallelism_sweep.py`.

![Parallelism sweep on Go2 flat terrain](docs/figures/parallelism_sweep.png)

### Observation latency, Method A vs. Method B (3 training seeds, 1,024 evaluation episodes each)

| Latency at evaluation | A: fall rate | B: fall rate | A: velocity error | B: velocity error |
|---|---|---|---|---|
| 0 ms | 12.1 ± 3.6% | 23.2 ± 9.9% | **0.165** | 0.641 |
| 40 ms | 69.2 ± 2.4% | **22.8 ± 12.0%** | 0.401 | 0.606 |
| 80 ms | 99.9% | **31.2 ± 13.4%** | 0.695 | 0.603 |
| 160 ms (unseen by B) | 100% | 87.4 ± 4.9% | 0.802 | 0.649 |

A is trained without latency; B samples 0–80 ms per robot and episode. B is far more robust to latency inside its
training range, but tracks velocity commands about 4× worse without latency and fails beyond its training range.
A falls slightly less often at 20 ms than at 0 ms (see the figure); this is unexplained and may be an evaluation artifact.
Whether B under-tracks because it learned a conservative gait or because 300 iterations are too few is not yet tested.
Evaluation is not bit-exact on GPU: re-running one condition changed its fall rate by about 1 percentage point.
Scripts: `scripts/run_latency_training.sh`, `scripts/plot_latency_training.py`; watch a policy with `scripts/play_delayed.py`.

![Method A vs. Method B under observation latency](docs/figures/latency_training.png)

The same collapse at 40 ms appears for policies trained without latency regardless of the number of parallel robots
(1 training seed each, `scripts/plot_latency.py`):

![Latency evaluation of the parallelism-sweep policies](docs/figures/latency.png)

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
├── mini_ppo/               # From-scratch PPO: networks, GAE buffer, PPO update, training, plots, tests
├── robust_quadruped_rl/    # Latency corruption and the delayed-observation Isaac Lab wrapper
├── configs/                # Method A and Method B training configs
├── scripts/                # Go2 training, checkpoint evaluation, 3D playback, and plot scripts
├── tests/                  # Unit tests for the corruption framework
├── docs/                   # Proposal, experiment plan, paper notes, theory notes, environment audit, troubleshooting
├── report/                 # Research report (draft)
└── results/                # Raw logs and generated figures (not committed)
```

## Reproducibility principles

- Every figure is generated from raw logs by a script. Committing the small evaluation CSV files is still to do.
- Experiments use fixed seeds; all seeds are reported, including failed runs.
- Checkpoints, videos, and raw logs are excluded from Git.
- Software versions and hardware are recorded for every experiment.
- Negative results are reported as they are.

## Limitations

- Simulation only. No sim-to-real deployment on a physical robot is part of this project.
- Only flat-terrain velocity tracking is planned at this stage.
- The corruption models are simplified approximations of real sensor behavior.

## License

[MIT](LICENSE)

## Acknowledgements

- [Isaac Lab](https://github.com/isaac-sim/IsaacLab): simulation framework and the official Unitree Go2 locomotion task.
- [RSL-RL](https://github.com/leggedrobotics/rsl_rl): PPO implementation used for the quadruped experiments.
- [CleanRL](https://github.com/vwxyzjn/cleanrl): reference for checking the from-scratch PPO implementation.
- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017; Schulman et al., *High-Dimensional Continuous Control Using Generalized Advantage Estimation*, ICLR 2016.
