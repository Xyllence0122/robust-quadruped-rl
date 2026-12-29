# Observation Latency in Learned Quadruped Locomotion: A Simulation Study

**Status: draft.** 3 training seeds on flat terrain, 1 on rough terrain (Section 4.6), simulation only.
Items marked **TODO** have no data yet and link to [`EXPERIMENT_GAPS.md`](../docs/EXPERIMENT_GAPS.md).
Revised on 2026-12-29 after experiments E1-E8. The first draft, based on 300 training iterations, read a trade-off into results that came from under-training.

## Abstract

Locomotion policies are often trained with immediate sensor readings, while real robots act on delayed ones. We measure how observation latency affects a PPO velocity-tracking policy for the Unitree Go2 in Isaac Lab. Policies trained without latency for 1,500 iterations fall in 70% of episodes at 40 ms and in all at 80 ms. Randomizing latency between 0 and 80 ms during training keeps the fall rate near 1% up to 80 ms, and tracks almost as well as the policy trained without latency when there is no delay (0.086 vs 0.082 m/s). The cost is 27% more mechanical power. Neither policy handles 160 ms, outside the training range. Adding the last 8 actions to the input removes the power cost and lowers the fall rate at 160 ms from 96% to 64%. After only 300 iterations, the same comparison suggested that robustness costs tracking accuracy. The latency-trained policies were under-trained: they barely walked, and their low fall rate came from standing still. On rough terrain (one training seed) the falls follow the same pattern, but the latency-trained policy still tracks worse without delay after 1,500 iterations, and its training curve was still rising. Robustness has to be measured together with the velocity reached, and with a training budget long enough for every method.

## 1. Introduction

Feedback control becomes less stable as delay grows. Tan et al. (2018) reported that locomotion policies trained without latency or actuator modeling did not work on their robot, and later work randomizes the delay during training (MMDR, 2021). We ask:

1. At what latency does a standard PPO policy fail?
2. How much does latency randomization help, inside and outside the training range?
3. What does it cost when there is no latency?

This is a baseline study. Latency randomization is an existing technique, not a contribution of this work.

## 2. Related work

See [`PAPER_NOTES.md`](../docs/PAPER_NOTES.md). Most relevant: Tan et al. (2018) on latency in sim-to-real transfer, MMDR (2021) on delay randomization, and the result that a constantly delayed MDP becomes an ordinary MDP once recent actions are added to the state (Liotet).

## 3. Method

**Task.** `Isaac-Velocity-Flat-UnitreeGo2`, Isaac Lab 3.0.0, Newton physics. Control runs at 50 Hz. The policy outputs 12 joint position targets from a 48-dimensional observation. An episode lasts 20 s or ends when the base touches the ground.

**Training.** RSL-RL PPO with the official Go2 flat settings: 4,096 robots, 24 steps per robot. The main results use 1,500 iterations (about 18 minutes on an RTX 4060 Laptop GPU). Section 4.2 reports the earlier runs with 300 iterations, the official default.

**Latency.** Sensor readings pass through a FIFO buffer that delays them by *k* control steps (20 ms each). The velocity command and previous action are not delayed, because the controller already knows them. The critic sees undelayed observations. The official uniform observation noise stays on for both actor and critic.

| Method | Latency during training | Actor input |
|---|---|---|
| A | None | Official observation |
| B | 0-4 steps (0-80 ms), drawn per robot and episode | Official observation, delayed |
| C1 | As B | B + the last 8 actions |
| C2, C3 | As B | B + the last 8 delayed readings; both (300 iterations only) |

**Evaluation.** Three training seeds (42, 43, 44), three evaluation seeds with 1,024 episodes each, deterministic policy. We report fall rate, the mean planar velocity error over each episode up to its end, and mechanical power (sum of |torque x joint velocity|). To check that a policy walks, it is also commanded 0.8 m/s in 8 directions without latency or pushes, and the velocity reached is divided by the velocity commanded.

## 4. Results

### 4.1 Latency, 1,500 iterations

Mean ± standard deviation over training seeds.

| Latency | A: fall rate | B: fall rate | C1: fall rate | A: velocity error | B: velocity error | C1: velocity error |
|---|---|---|---|---|---|---|
| 0 ms | 0.7 ± 0.6% | 0.4 ± 0.3% | 0.5 ± 0.2% | 0.082 | 0.086 | 0.086 |
| 20 ms | 1.8 ± 0.5% | 0.2 ± 0.1% | 0.2 ± 0.2% | 0.103 | 0.085 | 0.083 |
| 40 ms | 70.5 ± 7.6% | 0.3 ± 0.2% | 0.4 ± 0.1% | 0.358 | 0.090 | 0.085 |
| 80 ms | 100% | 1.0 ± 0.2% | 1.0 ± 0.6% | 0.704 | 0.112 | 0.092 |
| 160 ms | 100% | 95.9 ± 1.4% | 63.9 ± 12.8% | 0.782 | 0.529 | 0.339 |

Velocity error in m/s. Mechanical power without latency: A 47 ± 1 W, B 60 ± 7 W, C1 48 ± 3 W.

![Methods A, B and C1 under latency after 1,500 iterations](../docs/figures/latency_1500.png)

- A fails between 20 and 40 ms.
- Inside its training range, B almost never falls and tracks nearly as well as A. Without latency its velocity error is 0.004 m/s higher on average; in two of the three seeds the difference is 0.001 m/s or less.
- B needs more mechanical power than A without latency, in every seed (+10% to +41%). C1 does not.
- Neither B nor C1 extrapolates to 160 ms. C1 falls less often than B there in every seed, by 20 to 45 percentage points.
- All nine policies walk in every direction, at 92-105% of the commanded speed.

**Noise and dropout, never seen in training** (1 evaluation seed). Fall rate:

| Corruption | A | B | C1 |
|---|---|---|---|
| Extra noise, 4x the official range | 18.2 ± 6.9% | 3.2 ± 1.2% | 1.1 ± 0.3% |
| Extra noise, 8x | 99.8% | 90.6 ± 2.2% | 64.5 ± 10.2% |
| Dropout 50% per step and sensor group | 36.8 ± 4.5% | 0.8 ± 0.2% | 0.7 ± 0.5% |
| Dropout 75% | 100% | 45.8 ± 9.3% | 17.1 ± 3.0% |

When a lost reading is replaced by the last one, dropout is a random delay (on average 60 ms at 75%), so latency training carries over. Action history helps most at the hardest levels, in every seed.

### 4.2 The same comparison after 300 iterations

| Method | Fall 0 ms | Fall 80 ms | Velocity error 0 ms | Forward | Sideways | Backward |
|---|---|---|---|---|---|---|
| A | 12.3% | 99.9% | 0.166 | 0.97-1.11 | 0.98-1.10 | 0.97-1.02 |
| B | 23.9% | 30.8% | 0.637 | 0.01-0.02 | 0.00-0.26 | 0.58-1.13 |
| C1 (actions) | 17.9% | 25.0% | 0.436 | 0.00-0.01 | 0.44-0.96 | 1.06-1.14 |
| C2 (readings) | 3.6% | 7.3% | 0.747 | 0.00 | 0.00 | 0.00 |
| C3 (both) | 2.4% | 4.5% | 0.747 | 0.00 | 0.00 | 0.00 |

The last three columns are the velocity reached divided by the velocity commanded (range over training seeds).

![Methods A and B under latency after 300 iterations](../docs/figures/latency_training.png)

- After 300 iterations no latency-trained policy walks forward. B walks only backward, C1 backward and sideways, C2 and C3 not at all.
- A robot that never moves scores a velocity error of about 0.75 m/s. The low fall rates of B, C2 and C3 come from standing still, not from robust walking.
- Read on its own, this table suggests that latency randomization trades tracking accuracy for robustness, and that action history recovers part of the loss (43%). Section 4.1 shows both readings were artifacts of too little training.
- A also fell less often at 20 ms than at 0 ms (7.5% vs 11.8%, 9 of 9 pairs). Evaluation order, observation noise and pushes did not explain it (E1). After 1,500 iterations it is gone.

### 4.3 Observation noise

A policy trained without the official observation noise falls in 93% of episodes at 40 ms, against 70% with it (300 iterations, 3 training seeds each). The default noise already gives some protection against latency.

### 4.4 Number of parallel robots

Three training seeds, 98,304 samples per update, 300 iterations.

| Robots × steps | Fall rate | Velocity error (m/s) | Training time |
|---|---|---|---|
| 512 × 192 | 11.2 ± 3.2% | 0.162 ± 0.005 | 8.3 min |
| 2,048 × 48 | 10.6 ± 2.9% | 0.157 ± 0.014 | 4.2 min |
| 4,096 × 24 (official) | 9.6 ± 2.6% | 0.156 ± 0.005 | 3.4 min |
| 8,192 × 12 | 17.6 ± 0.5% | 0.325 ± 0.104 | 3.2 min |
| 16,384 × 6 | 36.2 ± 16.3% | 0.663 ± 0.067 | 3.2 min |

Performance drops once each robot collects 12 steps or fewer, consistent with the roughly 25-step limit in Rudin et al. (2021).

### 4.5 From-scratch PPO

On Pendulum-v1 (3 seeds), reward normalization raises the final return from −674 ± 208 to −163 ± 4. With raw rewards the critic barely learns.
Evaluated with the deterministic policy on 20 fixed episodes, the default setting reaches −125 ± 4. Treating the 200-step time limit as a termination lowers this to −987 ± 180.

### 4.6 Rough terrain (one training seed)

`Isaac-Velocity-Rough-UnitreeGo2`: stairs, slopes, boxes and random roughness, and a height scan in the input, which is delayed together with the other readings.
A and B, seed 42, 1,500 iterations. Both are evaluated on the same terrain patches, difficulty levels 0-5 of 0-9, 1,024 episodes per condition.

| Latency | A: falls | B: falls | A: velocity error (m/s) | B: velocity error (m/s) |
|---|---|---|---|---|
| 0 ms | 1.1% | 0.4% | 0.110 | 0.192 |
| 40 ms | 76.3% | 0.1% | 0.407 | 0.176 |
| 80 ms | 100% | 1.3% | 0.731 | 0.214 |
| 160 ms | 100% | 98.1% | 0.803 | 0.627 |

![Methods A and B under latency on rough terrain](../docs/figures/rough_latency.png)

- The falls follow the flat-terrain pattern: A fails between 20 and 40 ms, B holds up to 80 ms and fails at 160 ms.
- Without delay B tracks worse (0.192 against 0.110 m/s) and uses more power (72 W against 62 W). On flat ground, all six A and B policies lay between 0.079 and 0.088 m/s.
- B's terrain curriculum level averaged 4.8 over iterations 1,200-1,349 and 5.2 over the last 150; A's had stayed near 5.9 since iteration 750.
  B is probably under-trained here, as it was on flat ground at 300 iterations. This is inferred from the training curves and not yet tested.

## 5. Discussion

**Why did B track poorly after 300 iterations?** Two explanations were open:

- *Under-training.* B solves a harder problem in the same number of iterations. **Supported:** with 1,500 iterations B's velocity error without latency drops from 0.637 to 0.086 m/s, against 0.082 m/s for A.
- *Missing information.* At 80 ms, four recent actions have not yet shown up in the observation, and the policy does not know its delay. **Not needed inside the training range:** B tracks well without action history. Action history matters at 160 ms and for power, which suggests that B compensates with a stiffer, more energetic gait where C1 can estimate the state.

**Measuring robustness.** A policy that stands still rarely falls. Fall rate has to be reported together with the velocity actually reached.

**Training budget.** The official 300 iterations are enough for A but not for the latency-trained policies. Comparing methods at one fixed, short budget favours the easiest problem. Rough terrain repeats this at a larger scale: 1,500 iterations bring A to a plateau, while B is still climbing the terrain curriculum.

## 6. Limitations

- Simulation only, one robot model. Rough terrain has one training seed, and only difficulty levels 0-5 were evaluated.
- Observation latency only. Actuator delay, jitter, and packet loss are not modeled.
- 1,500 iterations is one longer budget, not a convergence test. C2 and C3 were not retrained, and Sections 4.3 and 4.4 still use 300 iterations.
- Latency is constant within an episode and a multiple of 20 ms.
- The actor observes base linear velocity, which a real Go2 cannot measure directly.
- Episodes that end in a fall are shorter, so velocity error is not fully comparable between conditions with different fall rates.
- Repeating one evaluation changed the fall rate by about 1 percentage point, because GPU simulation is not bit-exact.
- Mechanical power is computed from simulated joint torques; it is not a measured electrical power.

## 7. Next steps

1. Train B on rough terrain for longer (for example 3,000 iterations) and with two more seeds, to test whether its tracking gap is under-training (E8).
2. Find out what B does differently to use more power: gait frequency, stance width, joint stiffness.
3. Validate on a real quadruped, starting by measuring its actual sensor-to-action latency. **This needs hardware access.**

## References

1. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
2. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016. arXiv:1506.02438.
3. Rudin et al. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021. arXiv:2109.11978.
4. Tan et al. *Sim-to-Real: Learning Agile Locomotion for Quadruped Robots.* RSS 2018. arXiv:1804.10332.
5. *Vision-Guided Quadrupedal Locomotion in the Wild with Multi-Modal Delay Randomization.* arXiv:2109.14549, 2021.
6. Liotet. *Delays in Reinforcement Learning.* Doctoral dissertation, Politecnico di Milano. arXiv:2309.11096.
