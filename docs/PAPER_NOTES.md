# Paper Notes

First-pass notes on the papers this project builds on. "Read" says how much of the paper the note is based on.
Check the original before quoting a number.

## Summary

| Paper | Main idea | Use in this project |
|---|---|---|
| PPO (2017) and GAE (2016) | Stable on-policy updates; bias-variance control for advantages | Training algorithm; reimplemented in `mini_ppo/` |
| Rudin et al. (2021) | Thousands of robots on one GPU train walking in minutes | Reproduced at small scale |
| Tan et al. (2018) | Latency and actuator modeling are needed for transfer | Direct motivation for the latency study |
| Hwangbo et al. (2019) | Learned actuator model for sim-to-real | What the simulator still leaves out |
| Lee et al. (2020) | Proprioceptive history gives robust blind walking | Motivation for Method C |
| RMA (2021) | Infer hidden factors online from recent history | Alternative design for Method C |
| MMDR (2021) | Randomize observation delay during training | Closest to Method B |
| Pinto et al. (2017) | Critic sees more than the actor | Basis of our actor/critic split |
| Bouteiller et al. (2021) | Actor-critic designed for random delays | Shows alternatives to plain randomization |
| Liotet, *Delays in RL* | Delayed MDP + recent actions = ordinary MDP | Explains why Method B may under-perform |

## 1. PPO and GAE

Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017.
Schulman et al., [High-Dimensional Continuous Control Using GAE](https://arxiv.org/abs/1506.02438), ICLR 2016.
Read: see the full derivation in [`THEORY_NOTES.md`](THEORY_NOTES.md).

- **Problem.** Policy gradients are noisy, and large updates can destroy a policy.
- **Method.** GAE averages multi-step TD errors with weight λ. PPO clips the probability ratio, so several epochs on one batch stay close to the policy that collected it.
- **Limitation.** On-policy, so it needs a lot of data. Massive simulation makes this acceptable.
- **Relation.** `mini_ppo/` implements both. RSL-RL's PPO is used for the Go2 experiments.

## 2. Learning to Walk in Minutes

Rudin, Hoeller, Reist, Hutter, [arXiv:2109.11978](https://arxiv.org/abs/2109.11978), CoRL 2021. Read: Sec. 2-4.

- **Problem.** Training a locomotion policy took too long to iterate on.
- **Method.** Simulation and learning both run on one GPU with thousands of robots, plus a terrain curriculum.
- **Results.** Flat terrain in under 4 minutes, uneven terrain in about 20 minutes, with transfer to a real ANYmal. PPO struggled below about 25 consecutive steps per robot. The authors suggest 2,048-4,096 robots with batches of about 100k-200k.
- **Limitation.** The goal was training speed, not the most robust policy. On hardware, robustness dropped at high speed because of height-map errors.
- **Relation.** Our sweep shows the same pattern: 24 steps per robot works, while 12 and 6 degrade. Ours has one training seed, flat terrain, and a different robot and simulator.

## 3. Sim-to-Real: Learning Agile Locomotion for Quadruped Robots

Tan et al., [arXiv:1804.10332](https://arxiv.org/abs/1804.10332), RSS 2018. Read: method and experiments.

- **Problem.** Policies that are stable in simulation oscillate and fail on hardware, partly because simulated feedback is instantaneous.
- **Method.** Better actuator model, simulated latency (interpolated from an observation history), randomized dynamics, and a small observation space.
- **Results.** Trotting and galloping transferred to a Minitaur. Measured latency: about 3 ms in the motor controller and 15-19 ms in the locomotion controller. Training sampled 0-40 ms.
- **Limitation.** Flat ground and one robot. Without the actuator model or latency simulation the policies did not work on the robot, but there is no quantitative latency-only ablation.
- **Relation.** We measure that missing curve in simulation. Method A breaks between 20 and 40 ms, which is inside the range Tan et al. trained on. The robots and control rates differ, so the numbers are not directly comparable.

## 4. Learning Agile and Dynamic Motor Skills for Legged Robots

Hwangbo et al., [arXiv:1901.08652](https://arxiv.org/abs/1901.08652), *Science Robotics* 2019. Read: abstract.

- **Problem.** Real actuators are hard to model analytically.
- **Method.** Learn an actuator network from robot data, then train the policy in simulation with it.
- **Results.** ANYmal followed velocity commands more precisely and efficiently, ran faster, and recovered from falls.
- **Limitation.** Needs data from the target robot.
- **Relation.** We model observation latency only. Actuator delay is a separate effect and is not covered.

## 5. Learning Quadrupedal Locomotion over Challenging Terrain

Lee et al., [arXiv:2010.11251](https://arxiv.org/abs/2010.11251), *Science Robotics* 2020. Read: abstract.

- **Problem.** Hand-designed controllers are fragile on natural terrain.
- **Method.** A teacher with privileged information trains a student that only sees a history of proprioception.
- **Results.** Zero-shot transfer to two ANYmal generations on mud, snow, rubble, vegetation, and running water.
- **Limitation.** Blind: it reacts to terrain only after contact.
- **Relation.** Evidence that history can recover hidden state. Method C tests the same idea for latency.

## 6. RMA: Rapid Motor Adaptation

Kumar, Fu, Pathak, Malik, [arXiv:2107.04034](https://arxiv.org/abs/2107.04034), RSS 2021. Read: method and limitations.

- **Problem.** One fixed policy cannot suit every payload, terrain, and level of wear.
- **Method.** A base policy (100 Hz) receives a latent description of the environment. An adaptation module (10 Hz) estimates it from the last 50 states and actions (0.5 s).
- **Results.** Deployed on a Unitree A1 without fine-tuning.
- **Limitation.** Blind; fails on some sudden drops and leg obstructions. Latency is not studied as a variable.
- **Relation.** Latency could be treated as one more hidden factor to estimate online.

## 7. Multi-Modal Delay Randomization (MMDR)

[arXiv:2109.14549](https://arxiv.org/abs/2109.14549), 2021. Read: method and results.

- **Problem.** Control-pipeline latency hurts vision-guided locomotion on real robots.
- **Method.** Train on past observations with random delays. Proprioceptive delay is drawn once per episode from 0-40 ms.
- **Results.** On a Unitree A1, it travelled further than the no-delay baseline in all four real environments.
- **Limitation.** The focus is vision. Collisions did not improve in the forest test.
- **Relation.** **Method B is close to this, so delay randomization is not a new contribution of this project.** What we add is a sweep over latency with fall rate and tracking error, including delays outside the training range.

## 8. Asymmetric Actor-Critic

Pinto et al., [arXiv:1710.06542](https://arxiv.org/abs/1710.06542), 2017. Read: abstract.

- **Problem.** The simulator knows the full state, but the deployed policy does not.
- **Method.** Critic trained on full state, actor on partial observations.
- **Results.** Better learning on simulated tasks, and transfer to a real arm with domain randomization.
- **Relation.** Our critic sees undelayed observations. It still sees the official observation noise, so it is less privileged than in this paper.

## 9. Reinforcement Learning with Random Delays

Bouteiller, Ramstedt, et al., [arXiv:2010.02966](https://arxiv.org/abs/2010.02966), ICLR 2021. Read: abstract.

- **Problem.** Random action and observation delays break standard value estimation.
- **Method.** DCAC, a Soft Actor-Critic variant that partially resamples trajectories in hindsight.
- **Results.** Significantly better than SAC on delayed MuJoCo tasks.
- **Limitation.** Off-policy, so it does not drop into our PPO setup.
- **Relation.** A reference point if randomization plus history is not enough.

## 10. Delays in Reinforcement Learning

Liotet, doctoral dissertation, Politecnico di Milano, [arXiv:2309.11096](https://arxiv.org/abs/2309.11096). Read: Ch. 3, in part.

- **Main point.** With a constant delay, the last observed state plus the actions taken since then forms an ordinary MDP again. A "memoryless" policy ignores those actions.
- **Relation.** This gives a testable explanation for Method B's poor tracking. At 80 ms, 4 actions are still unobserved in their effect, but our policy only receives the previous one. It also does not know its own delay.

## What the literature suggests testing next

1. Add the last 4-8 actions to the observation (from 10).
2. Add observation history (from 5 and 6).
3. Check whether Method B is simply under-trained before claiming a robustness trade-off.

See [`EXPERIMENT_GAPS.md`](EXPERIMENT_GAPS.md).
