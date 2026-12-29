# Robust Quadruped Locomotion under Observation Corruptions

> **Status: work in progress.** A from-scratch PPO, a scaled-down reproduction of Rudin et al. (2021), a first
> latency study, and the first sensor-freeze experiment are done. All results below are **preliminary** (few seeds; flat terrain, plus one training seed on rough terrain).
> Where the work stopped and how to resume it: [`docs/STATUS.md`](docs/STATUS.md).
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
the critic, in every method except the noise-free baseline (E5). "Without latency" therefore does not mean noise-free.

### Corruption types (all implemented and evaluated)

| Corruption | Model | Evaluation levels |
|---|---|---|
| Latency | FIFO buffer delaying observations by *k* control steps | *k* = 0, 1, 2, 4, 8 (0 / 20 / 40 / 80 / 160 ms at the 50 Hz control rate) |
| Sensor noise | Extra uniform noise, as a multiple of each term's official noise range | 0, 1, 2, 4, 8 times |
| Dropout | Each sensor group (IMU, joints) loses its reading with probability *p* per step; the last one is kept | *p* = 25%, 50%, 75%, 90% |
| Freeze | A sensor group stops updating at a random time | IMU, joints, or both |

### Methods compared

| Method | Training observations |
|---|---|
| **A. Baseline PPO** | Official observations: default uniform noise, no added corruption |
| **B. Latency-randomized PPO** | Random latency of 0-80 ms per robot and episode |
| C. History-based policy | B plus the last 8 actions (C1), the last 8 delayed readings (C2), or both (C3) |

Every method is evaluated on the same grid of corruption conditions with **at least 3 random seeds**.
Robustness is judged by velocity-tracking error, fall rate, and episode length, not by reward alone.

## Progress

| Stage | Status |
|---|---|
| Environment audit and official compatibility check | Done ([`docs/ENVIRONMENT_AUDIT.md`](docs/ENVIRONMENT_AUDIT.md)) |
| Isaac Lab 3.0.0 install and Go2 training smoke test | Done (see measurements below) |
| RL theory notes, from MDP to PPO | Done ([`docs/THEORY_NOTES.md`](docs/THEORY_NOTES.md)) |
| From-scratch PPO (`mini_ppo/`) on Pendulum-v1 | Done: training, deterministic evaluation, and ablations of reward normalization, value clipping, and truncation (E7) |
| Scaled-down reproduction of Rudin et al. (2021): number of parallel robots | Done (3 training seeds) |
| Official Go2 flat baseline (3 seeds) | Trained; documentation of observations, actions, and rewards still to write |
| Observation corruption framework | Latency, noise, dropout, freeze, and history implemented, unit-tested, and evaluated (E6) |
| Latency experiment: Methods A, B, C (3 seeds) | Done at 300 and 1,500 iterations; at 300 the latency-trained policies were under-trained (E2) |
| Literature survey | First pass done ([`docs/PAPER_NOTES.md`](docs/PAPER_NOTES.md)) |
| Report | Draft ([`report/REPORT.md`](report/REPORT.md)) |
| Missing experiments | E0-E8 done ([`docs/EXPERIMENT_GAPS.md`](docs/EXPERIMENT_GAPS.md)) |
| Next topic: *Schrödinger's Dog: Walking on Borrowed Time* | First experiment (BT1) done at 300 and 1,500 iterations: the way of walking changes how long the robot lasts without sensor data, but no single gait is best ([proposal](docs/PROPOSAL.md), [experiment plan](docs/EXPERIMENT_PLAN.md), [related work](docs/RELATED_WORK.md)) |

## Preliminary results

Figures in `docs/figures/` are snapshots. The scripts named under each result regenerate them into `results/figures/`, but they need raw logs that are not in Git.
The evaluation results behind every figure are in [`docs/data/`](docs/data/README.md).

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

### Rudin et al. (2021), scaled down: fixed batch of 98,304 samples per update (3 training seeds)

| Robots × steps per robot | Fall rate | Velocity error (m/s) | Training time |
|---|---|---|---|
| 512 × 192 | 11.2 ± 3.2% | 0.162 ± 0.005 | 8.3 min |
| 2,048 × 48 | 10.6 ± 2.9% | 0.157 ± 0.014 | 4.2 min |
| 4,096 × 24 (official) | 9.6 ± 2.6% | 0.156 ± 0.005 | 3.4 min |
| 8,192 × 12 | 17.6 ± 0.5% | 0.325 ± 0.104 | 3.2 min |
| 16,384 × 6 | 36.2 ± 16.3% | 0.663 ± 0.067 | 3.2 min |

More robots shorten training until each robot collects too few steps per rollout, after which the policy degrades.
Mean ± std over training seeds 42, 43, 44 (E4); 300 iterations, 1,024 evaluation episodes per policy. Scripts: `scripts/run_parallelism_sweep.sh`, `scripts/plot_parallelism_sweep.py`.

![Parallelism sweep on Go2 flat terrain](docs/figures/parallelism_sweep.png)

### Observation latency: Methods A, B, and C1 (3 training seeds, 3,072 evaluation episodes each)

| Latency at evaluation | A: fall rate | B: fall rate | C1: fall rate | A: velocity error | B: velocity error | C1: velocity error |
|---|---|---|---|---|---|---|
| 0 ms | 0.7 ± 0.6% | 0.4 ± 0.3% | 0.5 ± 0.2% | 0.082 | 0.086 | 0.086 |
| 40 ms | 70.5 ± 7.6% | **0.3 ± 0.2%** | **0.4 ± 0.1%** | 0.358 | 0.090 | 0.085 |
| 80 ms | 100% | **1.0 ± 0.2%** | **1.0 ± 0.6%** | 0.704 | 0.112 | 0.092 |
| 160 ms (unseen in training) | 100% | 95.9 ± 1.4% | **63.9 ± 12.8%** | 0.782 | 0.529 | 0.339 |

1,500 PPO iterations. A is trained without latency; B samples 0-80 ms per robot and episode; C1 is B with the last 8 actions added to its input.

- Inside its training range B almost never falls and tracks almost as well as A. The price is mechanical power without latency: 60 W against 47 W, higher in every seed.
- Outside the range, at 160 ms, both fail, but C1 falls in 64% of episodes instead of 96%, and needs no extra power.
- All nine policies walk in all 8 directions at 92-105% of the commanded speed.
- Latency training also protects against extra sensor noise and dropout that no policy was trained on. At 75% dropout A always falls, B in 46% and C1 in 17% of episodes (E6).

![Methods A, B and C1 under observation latency after 1,500 iterations](docs/figures/latency_1500.png)

**After the official 300 iterations the picture was different, and misleading.** B fell less than A under delay but barely walked: its velocity error was 0.64 m/s at every latency,
close to the 0.75 m/s of a robot that never moves, and commanded forward it reached 1-2% of the speed (E3). Trained 5 times longer, the same setup gives the table above:
it was under-training, not a trade-off. A also fell less often at 20 ms than at 0 ms at 300 iterations (E1); at 1,500 this is gone.
Evaluation is not bit-exact on GPU: re-running one condition changed its fall rate by about 1 percentage point.
Scripts: `scripts/run_latency_training.sh`, `scripts/plot_latency_training.py`; watch a policy with `scripts/play_delayed.py`.

![Method A vs. Method B under observation latency after 300 iterations](docs/figures/latency_training.png)

The same collapse at 40 ms appears for policies trained without latency regardless of the number of parallel robots
(1 training seed each, `scripts/plot_latency.py`):

![Latency evaluation of the parallelism-sweep policies](docs/figures/latency.png)

### Observation latency on rough terrain (E8, 1 training seed, 1,024 evaluation episodes)

| Latency at evaluation | A: fall rate | B: fall rate | A: velocity error | B: velocity error |
|---|---|---|---|---|
| 0 ms | 1.1% | 0.4% | **0.110** | 0.192 |
| 20 ms | 2.1% | 0.2% | 0.140 | 0.172 |
| 40 ms | 76.3% | **0.1%** | 0.407 | 0.176 |
| 80 ms | 100% | **1.3%** | 0.731 | 0.214 |
| 160 ms (unseen in training) | 100% | 98.1% | 0.803 | 0.627 |

Same methods A and B on `Isaac-Velocity-Rough-UnitreeGo2` (stairs, slopes, boxes and random roughness; the input adds a height scan, which is delayed too),
1,500 iterations, training seed 42. Both policies are evaluated on the same terrain patches, difficulty levels 0-5 of 0-9.

- The falls look as on flat ground: A collapses at 40 ms, B holds up to 80 ms and fails at 160 ms.
- Without delay B tracks worse than A (0.19 against 0.11 m/s) and uses more power (72 W against 62 W). On flat ground that gap had closed by 1,500 iterations; here it has not.
- B was still improving when training stopped: its terrain curriculum level averaged 4.8 over iterations 1,200-1,349 and 5.2 over the last 150, while A's has stayed between 5.9 and 6.0 since iteration 750.
  The tracking gap is therefore probably under-training again, as on flat ground at 300 iterations. A longer run and more seeds would test this; neither has been run.

![Methods A and B under observation latency on rough terrain](docs/figures/rough_latency.png)

### Sensor freeze: does the way of walking matter? (BT1, 3 training seeds, 1,024 robots per condition)

Robots walk forward at 1.0 m/s, then sensor readings freeze at a random time while the policy keeps running.
Survival is the mean time until the fall within the next 5 s. All policies trained for 1,500 iterations.

| Gait | Body height | Survival, all frozen | Survival, IMU frozen | Fall rate at 40 ms latency | Mechanical power |
|---|---|---|---|---|---|
| A (official rewards) | 0.38 m | **2.85 ± 0.28 s** | 1.70 ± 0.06 s | 71% | **47 W** |
| Low body | 0.29 m | 2.02 ± 0.57 s | **3.97 ± 0.92 s** | **24%** | 69 W |
| Long steps | 0.38 m | 2.68 ± 0.26 s | 2.00 ± 0.07 s | 79% | 49 W |
| Short steps | 0.38 m | 2.84 ± 0.24 s | 1.69 ± 0.08 s | 82% | 50 W |

- The way of walking matters, but no gait is best everywhere. The low body lasts 2.3 times as long as A when only the IMU freezes, and 30% less long when everything freezes.
- The low body costs 45% more mechanical power than A, more in every seed.
- After only 300 iterations the low body looked best everywhere (4.1 s against 1.8 s) for 11% more power. That result came from under-trained policies.
- A policy that sees its last 8 actions (C1) barely notices frozen joint readings: at 1.0 m/s it stays up for 5 s in 99.8% of cases, A in 1%.
  Its own recent joint targets probably stand in for the missing joint positions.

Details, decision rule, and caveats: [`docs/EXPERIMENT_PLAN.md`](docs/EXPERIMENT_PLAN.md). Scripts: `scripts/evaluate_freeze.py`, `scripts/analyze_freeze.py`.

![Survival after sensor readings freeze, 1,500 iterations](docs/figures/bt1_freeze_gait_1500.png)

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
uv run pytest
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
├── robust_quadruped_rl/    # Latency, noise, dropout, freeze, and history in an Isaac Lab wrapper
├── configs/                # One training config per method and gait variant
├── scripts/                # Go2 training, checkpoint evaluation, 3D playback, and plot scripts
├── tests/                  # Unit tests for the corruption framework
├── docs/                   # Status, evaluation data, proposal, experiment plan, paper notes, theory notes, environment audit, troubleshooting
├── report/                 # Research report (draft)
└── results/                # Raw logs and generated figures (not committed)
```

## Reproducibility principles

- Every figure is generated by a script. The evaluation results behind it are in `docs/data/`.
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
