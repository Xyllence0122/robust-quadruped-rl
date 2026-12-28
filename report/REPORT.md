# Observation Latency in Learned Quadruped Locomotion: A Simulation Study

**Status: draft.** Results are preliminary: 3 training seeds for the latency study, 1 for the parallelism sweep, flat terrain, simulation only.
Items marked **TODO** have no data yet and link to [`EXPERIMENT_GAPS.md`](../docs/EXPERIMENT_GAPS.md).
Revised on 2026-12-29 after experiments E1, E3, E5 and E7. The first draft read Method B's low fall rate as robustness; that reading was wrong.

## Abstract

Locomotion policies are often trained with immediate sensor readings, while real robots act on delayed ones. We measure how observation latency affects a PPO velocity-tracking policy for the Unitree Go2 in Isaac Lab. Policies trained without latency fall in 69% of episodes at 40 ms and in almost all at 80 ms. Randomizing latency between 0 and 80 ms during training lowers the fall rate at 80 ms to 31%, but not because the policy walks robustly: after 300 iterations it walks backward and mostly stands still when commanded forward. Adding the last 8 actions to the input lowers the velocity error without latency from 0.637 to 0.436 m/s, still far from the 0.166 m/s of the policy trained without latency. Fall rate alone is therefore a misleading measure of robustness. A first policy trained for 1,500 iterations (one seed) closes the gap: it tracks as well as the policy trained without latency and falls in 1.5% of episodes at 80 ms. The remaining seeds are still to be trained.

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

**Training.** RSL-RL PPO with the official Go2 flat settings: 4,096 robots, 24 steps per robot, 300 iterations.

**Latency.** Sensor readings pass through a FIFO buffer that delays them by *k* control steps (20 ms each). The velocity command and previous action are not delayed, because the controller already knows them. The critic sees undelayed observations. The official uniform observation noise stays on for both actor and critic.

| Method | Latency during training |
|---|---|
| A | None |
| B | 0-4 steps (0-80 ms), drawn per robot and episode |

**Evaluation.** Three training seeds (42, 43, 44), 1,024 episodes per seed and latency, deterministic policy. We report fall rate and the mean planar velocity error over each episode, up to its end.

## 4. Results

### 4.1 Latency

Mean ± standard deviation over training seeds.

| Latency | A: fall rate | B: fall rate | A: velocity error (m/s) | B: velocity error (m/s) |
|---|---|---|---|---|
| 0 ms | 12.1 ± 3.6% | 23.2 ± 9.9% | 0.165 | 0.641 |
| 40 ms | 69.2 ± 2.4% | 22.8 ± 12.0% | 0.401 | 0.606 |
| 80 ms | 99.9% | 31.2 ± 13.4% | 0.695 | 0.603 |
| 160 ms | 100% | 87.4 ± 4.9% | 0.802 | 0.649 |

![Method A and Method B under latency](../docs/figures/latency_training.png)

- A fails between 20 and 40 ms.
- B falls far less than A at 40-80 ms, but this is not robust walking. Its velocity error is almost flat across latency and close to the 0.75 m/s of a robot that never moves (Section 4.2).
- B does not extrapolate to 160 ms.
- B varies much more between seeds than A.

### 4.2 Who actually walks? Adding history

Methods C1-C3 add the last 8 actions, the last 8 delayed readings, or both to B's input. 3 training seeds, 3 evaluation seeds, 300 iterations.
The last three columns are the velocity reached divided by the velocity commanded, at 0.8 m/s without latency (range over training seeds).

| Method | Fall 0 ms | Fall 80 ms | Velocity error 0 ms | Forward | Sideways | Backward |
|---|---|---|---|---|---|---|
| A | 12.3% | 99.9% | 0.166 | 0.97-1.11 | 0.98-1.10 | 0.97-1.02 |
| B | 23.9% | 30.8% | 0.637 | 0.01-0.02 | 0.00-0.26 | 0.58-1.13 |
| C1 (actions) | 17.9% | 25.0% | 0.436 | 0.00-0.01 | 0.44-0.96 | 1.06-1.14 |
| C2 (readings) | 3.6% | 7.3% | 0.747 | 0.00 | 0.00 | 0.00 |
| C3 (both) | 2.4% | 4.5% | 0.747 | 0.00 | 0.00 | 0.00 |

- C2 and C3 have the lowest fall rates and never move.
- Action history helps: C1 has a lower velocity error than B for every pair of seeds, and recovers about 43% of the tracking that B loses against A.
- No latency-trained policy walks forward after 300 iterations.

### 4.3 Observation noise and the 20 ms anomaly

- **Noise.** A policy trained without the official observation noise falls in 93% of episodes at 40 ms, against 70% with it (3 training seeds each). The default noise already gives some protection against latency.
- **Anomaly.** A falls less often at 20 ms than at 0 ms (7.5% vs 11.8%, same sign in 9 of 9 pairs of policy and evaluation seed). Evaluation order, observation noise, and random pushes do not explain it. The cause is open.

### 4.4 Number of parallel robots

One training seed, 98,304 samples per update.

| Robots × steps | Fall rate | Velocity error (m/s) | Training time |
|---|---|---|---|
| 512 × 192 | 9.5% | 0.157 | 8.5 min |
| 2,048 × 48 | 7.3% | 0.144 | 4.2 min |
| 4,096 × 24 | 7.7% | 0.151 | 3.4 min |
| 8,192 × 12 | 18.2% | 0.382 | 3.1 min |
| 16,384 × 6 | 43.5% | 0.637 | 3.2 min |

Performance drops once each robot collects 12 steps or fewer, consistent with the roughly 25-step limit in Rudin et al. (2021).

### 4.5 From-scratch PPO

On Pendulum-v1 (3 seeds), reward normalization raises the final return from −674 ± 208 to −163 ± 4. With raw rewards the critic barely learns.
Evaluated with the deterministic policy on 20 fixed episodes, the default setting reaches −125 ± 4. Treating the 200-step time limit as a termination lowers this to −987 ± 180.

## 5. Discussion

**Why might B track poorly?** Two explanations fit the data:

- *Under-training.* B solves a harder problem in the same 300 iterations, and its training curves were still improving at the end. A preview supports this explanation: with 1,500 iterations (seed 42 only) B tracks at 0.084 m/s without latency, like A, and falls in 1.5% of episodes at 80 ms. **TODO: E2**, remaining seeds.
- *Missing information.* At 80 ms, four recent actions have not yet shown up in the observation, but the policy receives only the last one and does not know its delay. E3 supports this in part: action history helps, but does not close the gap within 300 iterations.

**Measuring robustness.** A policy that stands still rarely falls. Fall rate has to be reported together with the velocity actually reached.

## 6. Limitations

- Simulation only, flat terrain, one robot model.
- Observation latency only. Actuator delay, jitter, and packet loss are not modeled.
- All results in Section 4 except the preview use 300 iterations, which is too few for the latency-trained policies.
- Latency is constant within an episode and a multiple of 20 ms.
- The actor observes base linear velocity, which a real Go2 cannot measure directly.
- Episodes that end in a fall are shorter, so velocity error is not fully comparable between conditions with different fall rates.
- Repeating one evaluation changed the fall rate by about 1 percentage point, because GPU simulation is not bit-exact.

## 7. Next steps

1. Finish the 1,500-iteration runs of A, B, and C1 (E2).
2. Sweep sensor noise and dropout (E6) and repeat the parallelism sweep with 3 seeds (E4).
3. Find out why A falls more often without latency than at 20 ms.
4. Validate on a real quadruped, starting by measuring its actual sensor-to-action latency. **This needs hardware access.**

## References

1. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
2. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016. arXiv:1506.02438.
3. Rudin et al. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021. arXiv:2109.11978.
4. Tan et al. *Sim-to-Real: Learning Agile Locomotion for Quadruped Robots.* RSS 2018. arXiv:1804.10332.
5. *Vision-Guided Quadrupedal Locomotion in the Wild with Multi-Modal Delay Randomization.* arXiv:2109.14549, 2021.
6. Liotet. *Delays in Reinforcement Learning.* Doctoral dissertation, Politecnico di Milano. arXiv:2309.11096.
