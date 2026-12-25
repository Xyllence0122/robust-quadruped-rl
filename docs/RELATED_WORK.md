# Related Work: Borrowed Time

Papers opened or checked while choosing the topic in [`PROPOSAL.md`](PROPOSAL.md), December 2026.
Papers behind the earlier latency study are in [`PAPER_NOTES.md`](PAPER_NOTES.md).

**How far each paper was read**

| Mark | Meaning |
|---|---|
| Full* | Full text, read through an automatic summary and not line by line |
| Part* | Same, but only part of the paper |
| Abstract | Abstract only |
| Record page only | Listing or summary page, not the paper |

No paper here has been read line by line yet. Check the original before quoting a number. Most 2026 entries are preprints.

**Read these first:** TARC, VAPS, Chronos Policy, Weddington et al. (low-cost quadruped).

## 1. Closest to this proposal

### TARC: Time-Adaptive Robotic Control
Sukhija et al., [arXiv:2510.23176](https://arxiv.org/abs/2510.23176), CoRL 2026. Read: Full*.

- **Problem.** Fixed control rates waste computation or react too slowly.
- **Method.** The policy outputs an action and how long to hold it. Each new decision has a small cost.
- **Results.** On an RC car and a real Unitree Go1, it matches high-rate controllers at less than half their control frequency.
- **Limitation.** No sensor loss, delay, or stale data tested on the Go1. No estimate of safe time. Explicit safety constraints are named as future work.
- **Relation.** **Closest work and required baseline.** TARC chooses not to look; here the data is taken away and may not come back.

### VAPS: Continue, Abort, or Fall
Ju et al., [arXiv:2610.01397](https://arxiv.org/abs/2610.01397), 2026. Read: Full*.

- **Problem.** A humanoid doing flips needs to know when to give up and how to land.
- **Method.** Predictors estimate whether each policy stays up over the next 50 steps (about 1 s), then the most ambitious safe behavior is chosen.
- **Results.** Far less head contact in simulation (Unitree G1, LimX Oli); side flips validated on a real LimX Oli.
- **Limitation.** Few hardware trials, one real motion. Switches among fixed behaviors; stale data is not addressed.
- **Relation.** Shows that short-horizon fall prediction works, so prediction alone is not new. New here: the prediction depends on data age, and the gait changes to improve it.

### Chronos Policy: Learning Robot Policies on Physical Time
Wang, Clark, Song, [arXiv:2610.13929](https://arxiv.org/abs/2610.13929), 2026. Read: Full*.

- **Problem.** Policies assume a fixed observation and action rate, which breaks when delays or rates change.
- **Method.** A diffusion transformer conditioned on observation capture times and action execution times, with time-aware rotary encoding and randomized timing in training.
- **Results.** Better on dynamic and multisensory manipulation, unchanged on slow tasks. With all timing disturbances combined, success on the simulated conveyor task is still only 32.7%.
- **Limitation.** Imitation learning and manipulation only, actions at 20 Hz. Variable control rates are left to future work.
- **Relation.** **Time-stamped input comes from here** and must be credited.

### Reinforcement Learning on Cost-Constrained Quadrupedal Hardware
Weddington, Ölveczky, Baccus, [arXiv:2607.26434](https://arxiv.org/abs/2607.26434), 2026. Read: Full*.

- **Problem.** Cheap robots have more than 50 ms of transport delay and noisy motor feedback.
- **Method.** A recurrent (LSTM) policy with a learned servo model in place of real joint feedback. The IMU is still used.
- **Results.** The gait keeps going under +320 ms of extra latency in simulation and transfers to a Mini Pupper 2.
- **Limitation.** One platform; no measurement of how long the gait stays stable, and no explicit change of speed or gait.
- **Relation.** **Warning for this proposal:** memory alone may already handle long delays. A recurrent baseline is mandatory.

### Lights Out: Training RL Agents Robust to Temporary Blindness
Ordonez et al., [arXiv:2312.02665](https://arxiv.org/abs/2312.02665), 2023. Read: Full*.

- **Method.** The agent rolls a hidden state forward with its own actions while observations are missing.
- **Results.** Survives blind stretches longer than those seen in training, in small gridworld mazes.
- **Limitation.** 3 seeds, high variance, no physical system, no estimate of safe blind time.
- **Relation.** Same situation, far simpler setting.

## 2. Late, missing, or asynchronous observations

| Paper | Main point | Relation | Read |
|---|---|---|---|
| Singh et al., [InFuser](https://arxiv.org/abs/2203.08715), 2022 | Neural CDEs fuse sensors with different rates into continuous-time actions (behavior cloning) | Earlier answer to multi-rate sensing; no RL or locomotion | Abstract |
| Chen et al., [Impaired Observability](https://arxiv.org/abs/2306.01243), 2023 | Regret bounds for RL with delayed and missing states | Theory: learning stays efficient in the tabular case | Abstract |
| Ryabchenko, Mou, [Action-Triggered Observations](https://arxiv.org/abs/2510.02149), 2025 | The chosen action changes the chance of getting an observation; agents commit to action sequences in between | Useful formalism for acting between readings | Abstract |
| Imai et al., [MMDR](https://arxiv.org/abs/2109.14549), IROS 2022 | Delay randomization for vision and proprioception on a real A1 | Basis of the delay-randomized baseline; see `PAPER_NOTES.md` | See there |
| Dwedar et al., [Multi-Robot Coordination](https://arxiv.org/abs/2609.27816), 2026 | Commands carry a validity time and are rejected when stale (Go2 and a robot car) | Validity time is set by hand, not learned, and used for slow navigation | Part* |

## 3. Choosing when to sense or act

| Paper | Main point | Relation | Read |
|---|---|---|---|
| Treven et al., [TaCoS](https://arxiv.org/abs/2406.01163), 2024 | Policy also predicts how long to apply an action; solvable with standard RL | Framework behind TARC | Abstract |
| Bellinger et al., [DMSOA](https://arxiv.org/abs/2307.02620), 2023 | Repeats an action several times to save measurement cost | Skipping observations is a choice, not a failure | Abstract |
| Nguyen, [Decoupled Continuous-Time RL](https://arxiv.org/abs/2602.14587), 2026 | Actor-critic for irregular time steps | Option if the control rate is varied later | Abstract |
| Gangapurwala et al., [Low-Frequency Control](https://arxiv.org/abs/2209.14887), ICRA 2023 | Real ANYmal C walks with control as slow as 8 Hz; slow policies are less sensitive to actuation latency | Faster control is not automatically safer | Abstract |

## 4. Walking with little or late feedback

| Paper | Main point | Relation | Read |
|---|---|---|---|
| Raffin et al., [Open-Loop Baseline](https://arxiv.org/abs/2310.05808), 2023 | Simple oscillators walk without feedback; deep RL degrades more under sensor noise or failure | Supports BT1: some gaits need less feedback | Abstract |
| Shafiee et al., [DeepTransition](https://arxiv.org/abs/2306.07419), 2023 | Avoiding falls (viability) explains gait transitions better than energy | Supports changing gait to stay safe | Abstract |
| Ashtiani et al., [Hybrid Leg Compliance](https://arxiv.org/abs/2101.12255), 2021 | Springy legs tolerate up to 60 ms of delay or 20 Hz control in drop landings | Hardware route to the same goal | Abstract |
| Sun et al., [Hierarchical CNS-Inspired Control](https://arxiv.org/abs/2404.17815), 2024 | Separate rhythm and modulation networks are robust to sensorimotor delay | Alternative architecture | Abstract |
| Wang, [Receding-Horizon Stair Policies](https://arxiv.org/abs/2612.40820), 2026 | Adaptation of stair policies in simulation. A search excerpt gives 26.6% and 20.3% success when five planned steps run without feedback | Suggests that even short open-loop stretches are costly on stairs. Not in the abstract; full text could not be opened | Abstract + excerpt |

## 5. Diagnosis, faults, and wear

Reviewed for an earlier topic. They matter here as causes of bad data or as related safety methods.

| Paper | Main point | Read |
|---|---|---|
| Parate et al., [Latency on a Low-Cost Quadruped](https://arxiv.org/abs/2612.01882), 2026 | Reading 12 joints takes about 240 ms, so the robot walks open-loop on an observer. **Real example of stale data** | Abstract |
| Ziegler et al., [Sensor Diagnosis and Repair](https://arxiv.org/abs/2610.36852), 2026 | Repairs corrupted inputs around a frozen Go2 policy; success rises from 259 to 429 of 640 episodes offline, 382 online. Simulation only | Abstract |
| Tian, [SSRN 7345456](https://ssrn.com/abstract=7345456), 2026 | Diagnoses torque loss, delay, bias, noise, and command loss on a simulated Go2 with a squat probe before walking. Mixed causes and hardware not covered | Record page only |
| Ni et al., [Active Fault Diagnosis](https://arxiv.org/abs/2606.19590), RA-L 2026 | Safe probing motions that tell sensor and actuator faults apart in under 50 ms | Abstract |
| Zhang et al., [Joint-Health-Aware RL](https://arxiv.org/abs/2610.41348), 2026 | Estimates the health of each joint and redistributes effort | Abstract |
| Turrisi et al., [Mixture-of-Experts Fault Tolerance](https://arxiv.org/abs/2606.25965), 2026 | Fault diagnosis activates specialized locomotion experts | Abstract |
| Zhong et al., [FT-WBC](https://arxiv.org/abs/2606.24466), 2026 | Fault-tolerant whole-body control for a legged manipulator, tested on hardware | Abstract |
| Kiet, Binh, [Diagnose, Recover, Certify](https://arxiv.org/abs/2609.20304), AAAI 2027 | Calibrated lower bound on return, or abstain. Similar in spirit to a cautious Borrowed Time estimate | Abstract |
| Ségas et al., [Battery-Limited Locomotion](https://arxiv.org/abs/2611.22231), 2026 | Thermally aware Go2 policy walks 174 min instead of 19 min with a 5 kg payload | Abstract |

## 6. Background and other directions considered

| Paper | Main point | Read |
|---|---|---|
| Frey et al., [Advances, Challenges, and Opportunities for Legged Robots](https://arxiv.org/abs/2607.28952), *Science Robotics* 2026 | Review. Names safety verification and missing benchmarks as open, and notes that robot data is often asynchronous and delayed | Part* |
| Liu et al., [LocoFormer](https://arxiv.org/abs/2509.23745), CoRL 2025 | One long-context policy adapts to unseen robots and learns from early falls | Abstract |
| Smith et al., [Legged Robots that Keep on Learning](https://arxiv.org/abs/2110.05457), 2021 | Real-world fine-tuning on an A1 | Abstract |
| Smith et al., [APRL](https://arxiv.org/abs/2310.17634), 2023 | Learns to walk in the real world within minutes and keeps improving | Abstract |
| Minelli, Vassiliades, [Continual RL for Quadrupeds](https://arxiv.org/abs/2311.06828), 2023 | Measures transfer and forgetting across environments | Abstract |
| Wang et al., [Learning While Deploying](https://arxiv.org/abs/2605.00416), 2026 | Fleet-scale RL on 16 dual-arm robots | Abstract |
| Yu et al., [Learning from Fleet Experience](https://arxiv.org/abs/2610.25736), 2026 | Shared learning across 96 robots | Abstract |
| Liu et al., [Microrobot RL](https://arxiv.org/abs/2512.24740), 2025 | Small locomotion policy on a 5 MHz microcontroller | Abstract |
| Alvarez et al., [Around the World](https://arxiv.org/abs/2610.02728), 2026 | Fully onboard learned locomotion on a 270 g quadruped | Abstract |

Names that came up in searches but were not opened, so they have no notes: DreamFLEX, MetaLoco, URMA, MOSEAC, SafeFall.

## What this means for the proposal

1. Time-stamped input, delay randomization, variable action duration, and short-horizon fall prediction all exist. None of them can be claimed as new.
2. The remaining gap is a calibrated safe time that depends on data age, plus gait changes that extend it, on a quadruped.
3. The two strongest threats are TARC with a safety constraint and a well-trained recurrent policy.
4. Still to search: self-triggered control for legged robots, survival analysis in robotics, and the papers that cite TARC and VAPS.
