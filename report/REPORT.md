# Observation Latency in Learned Quadruped Locomotion: A Simulation Study

**Status: draft.** Results are preliminary: 3 training seeds for the latency study, 1 for the parallelism sweep, flat terrain, simulation only.
Items marked **TODO** have no data yet and link to [`EXPERIMENT_GAPS.md`](../docs/EXPERIMENT_GAPS.md).

## Abstract

Locomotion policies are often trained with immediate sensor readings, while real robots act on delayed ones. We measure how observation latency affects a PPO velocity-tracking policy for the Unitree Go2 in Isaac Lab. Policies trained without latency fall in 69% of episodes at 40 ms and in almost all at 80 ms. Randomizing latency between 0 and 80 ms during training lowers the fall rate at 80 ms to 31%, but velocity error without latency rises from 0.165 to 0.641 m/s, and the policy still fails at 160 ms. Whether this cost comes from too little training or from missing information in the observation is open.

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
- B is far more stable inside its training range, but does not extrapolate to 160 ms.
- B's velocity error is almost flat across latency, so it tracks poorly everywhere rather than only when delayed.
- B varies much more between seeds than A.

### 4.2 Number of parallel robots

One training seed, 98,304 samples per update.

| Robots × steps | Fall rate | Velocity error (m/s) | Training time |
|---|---|---|---|
| 512 × 192 | 9.5% | 0.157 | 8.5 min |
| 2,048 × 48 | 7.3% | 0.144 | 4.2 min |
| 4,096 × 24 | 7.7% | 0.151 | 3.4 min |
| 8,192 × 12 | 18.2% | 0.382 | 3.1 min |
| 16,384 × 6 | 43.5% | 0.637 | 3.2 min |

Performance drops once each robot collects 12 steps or fewer, consistent with the roughly 25-step limit in Rudin et al. (2021).

### 4.3 From-scratch PPO

On Pendulum-v1 (3 seeds), reward normalization raises the final return from −674 ± 208 to −163 ± 4. With raw rewards the critic barely learns.

## 5. Discussion

**Why might B track poorly?** Two explanations fit the data:

- *Under-training.* B solves a harder problem in the same 300 iterations. **TODO: E2.**
- *Missing information.* At 80 ms, four recent actions have not yet shown up in the observation, but the policy receives only the last one and does not know its delay. **TODO: E3.**

**Unexplained result.** Method A falls less often at 20 ms than at 0 ms. This may be an evaluation artifact, so differences of a few percentage points should not be interpreted yet. **TODO: E1.**

## 6. Limitations

- Simulation only, flat terrain, one robot model.
- Observation latency only. Actuator delay, jitter, and packet loss are not modeled.
- Latency is constant within an episode and a multiple of 20 ms.
- The actor observes base linear velocity, which a real Go2 cannot measure directly.
- Episodes that end in a fall are shorter, so velocity error is not fully comparable between conditions with different fall rates.
- Repeating one evaluation changed the fall rate by about 1 percentage point, because GPU simulation is not bit-exact.

## 7. Next steps

1. Rule out an evaluation artifact at 0-20 ms (E1).
2. Train both methods longer (E2).
3. Add action and observation history (E3).
4. Validate on a real quadruped, starting by measuring its actual sensor-to-action latency. **This needs hardware access.**

## References

1. Schulman et al. *Proximal Policy Optimization Algorithms.* arXiv:1707.06347, 2017.
2. Schulman et al. *High-Dimensional Continuous Control Using Generalized Advantage Estimation.* ICLR 2016. arXiv:1506.02438.
3. Rudin et al. *Learning to Walk in Minutes Using Massively Parallel Deep Reinforcement Learning.* CoRL 2021. arXiv:2109.11978.
4. Tan et al. *Sim-to-Real: Learning Agile Locomotion for Quadruped Robots.* RSS 2018. arXiv:1804.10332.
5. *Vision-Guided Quadrupedal Locomotion in the Wild with Multi-Modal Delay Randomization.* arXiv:2109.14549, 2021.
6. Liotet. *Delays in Reinforcement Learning.* Doctoral dissertation, Politecnico di Milano. arXiv:2309.11096.
