# Schrödinger's Dog: Walking on Borrowed Time

**When sensor data is asynchronous, late, or missing, how long can a quadruped keep walking safely?**

Research proposal, draft of 2026-12-25. Only the first experiment (BT1) has been run; the text below the update notes is the original draft.

> **Update, 2026-12-28, after BT1** (details in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md)):
>
> - **Supported.** The way of walking changes how long the robot lasts: at 1.0 m/s with all readings frozen, a low-body gait lasts 4.1 s of 5 s, the official gait 1.8 s.
> - **Weakened.** "Being cautious all the time is expensive" does not hold on flat ground. The low-body gait falls less and tracks better with fresh data, for about 11% more mechanical power.
>   "Always walk low" has to be added to the BT3 baselines, and the case for *switching* gaits has to come from settings where a low body is costly (rough terrain, obstacles, payload).
> - **Update, 2026-12-29: both points above came from policies trained for only 300 iterations.** Repeated at 1,500 iterations (3 seeds):
>   the way of walking still changes how long the robot lasts, but no gait is best everywhere. The low body lasts 2.3 times as long as A when only the IMU freezes at 1.0 m/s, and 30% less long when everything freezes.
>   It now costs 45% more mechanical power, so "being cautious all the time is expensive" holds again. Whether a policy can switch gaits when data goes missing is the open question (BT3).
> - **New, 2026-12-29.** A policy that sees its last 8 actions survives frozen joint readings almost always (97-100% stay up for 5 s; A, while walking, 1%). Its own commands act as an internal estimate of the joints.
>   Any Borrowed Time estimate has to be compared against this simple input, and the freeze protocol has to say which inputs can go stale.
> - **To be rewritten.** The table under "Motivation" comes from under-trained policies. With 1,500 iterations (3 seeds, E2) B tracks almost as well as A (0.086 vs 0.082 m/s) and falls in 1% of episodes at 80 ms.
>   "Robustness costs tracking" does not survive this. What survives: B needs 27% more mechanical power than A without latency, and B still falls in 96% of episodes at 160 ms, outside its training range.
>   Action history (C1) removes the power cost and lowers the falls at 160 ms to 64%, but does not solve it either.

## Summary

A robot dog's sensor data can arrive late, at different rates, or not at all.
The goal is a policy that uses the age of each reading to estimate how much longer it can walk safely, and changes how it walks to extend that time.
This remaining time is called **Borrowed Time**. The work starts in simulation on a Unitree Go2 and then moves to hardware.

**About the name.** In Schrödinger's thought experiment, nobody can tell whether the cat is alive until the box is opened.
Until the next reading arrives, the robot dog cannot tell whether it is standing or already falling. Every step it takes is on borrowed time.
This is only a metaphor; no quantum mechanics is involved.

## Motivation

The question comes from the latency study in this repository (flat terrain, simulation, 3 training seeds, preliminary):

| Latency | A, no latency in training: fall rate | B, 0-80 ms in training: fall rate | A: velocity error | B: velocity error |
|---|---|---|---|---|
| 0 ms | 12.1% | 23.2% | 0.165 m/s | 0.641 m/s |
| 40 ms | 69.2% | 22.8% | 0.401 m/s | 0.606 m/s |
| 80 ms | 99.9% | 31.2% | 0.695 m/s | 0.603 m/s |
| 160 ms | 100% | 87.4% | 0.802 m/s | 0.649 m/s |

- B tracks velocity about 4 times worse than A even when the data is fresh.
- B fails outside its training range.

Being cautious all the time is expensive and still not safe. A robot that knows how long it can last could be cautious only when it has to be.
B may also simply be under-trained. That has to be ruled out first (E2 in [`EXPERIMENT_GAPS.md`](EXPERIMENT_GAPS.md)).

## Impact

When data is late or missing, a controller treats old readings as the current state, so its actions no longer match the real posture.

- **Falls and damage** to the robot, its payload, or people nearby.
- **Aborted missions** in inspection or rescue, where nobody can pick the robot up.
- **Needless caution.** Without an estimate, the only options are walking slowly all the time or stopping at once, and an emergency stop at speed can itself cause a fall.

Stale data is a real hardware problem: on one low-cost quadruped, reading all 12 joints takes about 240 ms, so its controller walks open-loop on a software observer ([Parate et al., 2026](https://arxiv.org/abs/2612.01882)).
No industry statistics on falls caused by sensor interruption were found.

## Research question

> When sensor data is asynchronous, delayed, or interrupted, can a quadruped use the age of each reading to estimate its Borrowed Time accurately, and extend it by changing how it walks?

Late, asynchronous, and missing data are treated as one variable: **how old each reading is**.

## What exists and what is missing

Full notes are in [`RELATED_WORK.md`](RELATED_WORK.md).

| Work | Already done | Difference from this proposal |
|---|---|---|
| [TARC](https://arxiv.org/abs/2510.23176) | Policy outputs an action and how long to hold it; tested on a real Go1 | The policy chooses when to update. No forced sensor loss and no estimate of safe time. **Closest work** |
| [VAPS](https://arxiv.org/abs/2610.01397) | Predicts whether a humanoid stays up for about 1 s and switches to a backup | Chooses among fixed behaviors; does not address stale data |
| [Chronos Policy](https://arxiv.org/abs/2610.13929) | Conditions on observation and action times; handles asynchronous data | Imitation learning for manipulation, no balance. **Time-stamped input is its idea, not a contribution here** |
| [Low-cost quadruped RL](https://arxiv.org/abs/2607.26434) | Recurrent policy whose gait survives +320 ms of extra latency | No estimate of how long it can last. **Shows that a memory baseline will be strong** |
| [Lights Out](https://arxiv.org/abs/2312.02665) | Agents that survive temporary blindness | Gridworld only, no estimate |

A first search found no quadruped work that estimates the remaining safe time from data age and changes the gait to extend it.
This is not proof that none exists. The search must be repeated before the experiments start.

**Claimed contribution:** the calibrated estimate, and the behavior that extends it. Not time-stamped input, delay randomization, or fall prediction in general.

## Method

```mermaid
flowchart LR
    S[Data gets old or stops] --> E[Estimate Borrowed Time]
    E --> Q{Enough left?}
    Q -->|yes| G[Use a more stable gait]
    G -->|new or older data| E
    G -->|data back to normal| N[Walk normally]
    Q -->|no| X[Slow down and stop safely]
```

1. **Age the data.** In simulation, IMU and joint readings arrive at different rates, with delays, drops, and sudden interruptions. Every reading carries its measurement time. The robot is not told when an interruption will end.
2. **Learn the estimate.** Cut the sensors from many different states and record the time to fall. Inputs are recent states, the age of each reading, and the actions sent since then. Robots that never fall before the time limit are kept as censored data, not dropped.
3. **Report a cautious value.** The output is the time that is safe with 95% probability, and that probability is checked against outcomes.
4. **Learn to extend it.** A PPO policy may slow down, widen its stance, or shorten its steps as data gets older. When the estimate approaches the time needed to stop safely, it stops.

**Fixed on purpose.** Control stays at 50 Hz (one action every 20 ms) while data may arrive at any time. Changing the control rate as well would hide where an improvement comes from.

**Out of scope.** Only the policy loses data. The motor drivers still close their own joint loops. Loss of motor power is not covered.

## Experiments

Six experiments, each with a stopping rule, are described in [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md). The first one decides whether the topic holds at all.

## Resources

| Resource | Use | Needed |
|---|---|---|
| Unitree Go2 or a lab-built quadruped | Hardware tests; must expose sensor data and accept joint commands | Hardware phase. Check the exact model first |
| GPU workstation | Many parallel simulations and seeds | Recommended; the current 8 GB laptop runs flat-terrain training |
| Isaac Lab, RSL-RL | Simulation and PPO | Yes, already in use |
| Safety tether, mats, emergency stop | Prevent damage and injury | Hardware phase |
| Motion capture | Ground-truth speed and posture | Optional |

No robot arm is needed. Interruptions are created in software, so no hardware has to be damaged.

## Targets

Provisional. They will be revised after experiment 1.

| Target | Provisional criterion |
|---|---|
| Accurate | Cases predicted safe with 95% probability are safe 93-97% of the time |
| Lasts longer | Half the falls of the best baseline at a similar average speed |
| No cost when data is fresh | Velocity error at most 5% above the standard policy |
| Works on hardware | On a Go2, lower Borrowed Time leads to earlier slowing and fewer falls |

The aim is lower risk within a stated range of speed, terrain, delay, and interruption length. It is not a guarantee that the robot never falls.

## Risks

- **The estimate and the policy depend on each other.** Changing the policy can invalidate the estimate. Update them in turn and re-check calibration on new data.
- **A recurrent policy may already be enough.** If memory plus delay randomization matches this method, the contribution shrinks to the estimate itself.
- **Simulation may be optimistic.** Real friction and motors differ, so hardware tests start with a larger safety margin.
- **Novelty can disappear.** TARC lists explicit safety constraints as future work.

## How the topic was chosen

| Topic considered | Why it was not chosen |
|---|---|
| Online diagnosis of why a gait degrades (motor, battery, latency, slip) | Several 2026 papers already cover large parts of it |
| Microcontroller reflex that takes over when the main computer hangs | One search found no systematic study, but the idea is narrower; it could become an application of this work |
| Locomotion without a global clock | Core idea already in Chronos Policy; kept here as the setting, not the contribution |
| Learning from falls after deployment | Already active for legged robots and robot fleets |
| Certified safety of learned locomotion | Still open, but needs much heavier theory |
