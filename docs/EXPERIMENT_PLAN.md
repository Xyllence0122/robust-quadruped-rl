# Experiment Plan: Borrowed Time

Experiments for [`PROPOSAL.md`](PROPOSAL.md). **BT1 is done (300 iterations on 2026-12-28, repeated at 1,500 on 2026-12-29); BT2-BT6 have not been run.**
They are numbered BT1-BT6 to keep them apart from E0-E8 in [`EXPERIMENT_GAPS.md`](EXPERIMENT_GAPS.md), which repair and extend the finished latency study.

## Order

| Step | What | Why first |
|---|---|---|
| 0 | E0 and E1 | Save the raw data and explain the 20 ms anomaly. BT1 builds on the same evaluation script |
| 1 | **BT1** | Decides whether the topic holds |
| 2 | E2 and E3 | A properly trained delay-randomized policy and a memory policy are baselines for BT3 |
| 3 | BT2, BT3 | The estimate, then the behavior |
| 4 | BT4, BT5 | Asynchronous data, then unseen conditions |
| 5 | BT6 | Hardware |

| # | Question | Stop or change if |
|---|---|---|
| BT1 | Does the way of walking change how long the robot lasts without data? | All ways of walking last about equally long: change topic |
| BT2 | Can the remaining time be predicted? | Speed alone predicts it equally well: use a simple rule instead |
| BT3 | Can the policy last longer than the baselines? | It does not beat "slow down when data is old": keep only the estimate as a contribution |
| BT4 | Does one policy also handle asynchronous and delayed data? | It only helps with full interruption: narrow the scope to that |
| BT5 | Does it hold in unseen conditions? | Calibration breaks: report the range where it is valid |
| BT6 | Does it work on a real robot? | Simulation is too optimistic: recalibrate with robot data first |

## BT1. Does the way of walking matter?

**Setup.** Task `Isaac-Velocity-Flat-UnitreeGo2`, 50 Hz control, existing checkpoints of methods A and B, 3 training seeds each.

**Procedure.**
1. Let each robot walk normally, then freeze its sensor readings at a random time after it has reached a steady gait.
2. Keep the policy running on the frozen readings. The velocity command and the previous action stay current, as in the latency study.
3. Record the time from the freeze to the fall. A robot still up at the time limit is recorded as "at least this long" (censored).

**Conditions.**

| Part | Vary | Needs training |
|---|---|---|
| BT1a | Commanded speed: 0, 0.5, 1.0 m/s | No |
| BT1b | Which readings freeze: all, IMU only, joints only | No |
| BT1c | Way of walking **at the same speed**: stance width, step frequency, body height | Yes, a few policy variants |

BT1c is the real test. BT1a alone is not enough, because "slower is safer" is obvious and needs no learned estimate.

**Needs code.**
- New: a freeze option next to `robust_quadruped_rl/corruptions/latency.py`, with a start time per robot, a sensor mask, and unit tests for start, reset, and mask.
- New: an evaluation script that stores one row per robot. `evaluate_checkpoints.py` only stores averages.
- The base linear velocity is part of the observation but cannot be measured directly on a real robot. Report results with it frozen together with the IMU.

**Report.** Survival curves, the median time to fall, and the mean survival time up to the limit, per training seed. Check that the achieved speed, not only the commanded speed, matches in BT1c.

**Decision rule (provisional, fixed before running).** Continue if, at matched speed, the best way of walking lasts at least 1.5 times as long as the worst, in the same direction for all 3 training seeds.

### Result of BT1a and BT1b (2026-12-28)

Run with `scripts/run_missing_experiments.sh bt1`, analysed with `scripts/analyze_freeze.py`.
Methods A and B, 3 training seeds, 1,024 robots per condition, freeze at a random time 3-5 s after reset, pushes off, no latency, censored 5 s after the freeze.
Data: `docs/data/bt1_freeze_ab.csv.gz` (one row per robot), `docs/data/bt1_freeze_ab_summary.csv`. Figure: `docs/figures/bt1_freeze_ab.png`.

Mean survival time in the 5 s after the freeze (RMST, mean ± std over training seeds), Method A:

| Command | Nothing frozen | Joints frozen | IMU frozen | All frozen | Speed actually walked |
|---|---|---|---|---|---|
| 0 m/s | 4.99 s | 4.97 ± 0.03 s | 3.31 ± 0.17 s | 2.46 ± 0.51 s | 0.00 m/s |
| 0.5 m/s | 4.88 s | 2.44 ± 0.25 s | 2.47 ± 0.16 s | 1.42 ± 0.15 s | 0.51 m/s |
| 1.0 m/s | 4.99 s | 2.27 ± 0.04 s | 2.60 ± 0.11 s | 1.75 ± 0.29 s | 0.99 m/s |

**Findings.**
1. **Method B does not walk forward.** With a forward command of 0.5 or 1.0 m/s, B moves at 0.02 and 0.01 m/s, with 1-3 foot touchdowns per second instead of A's 17-20.
   Its long survival in this experiment therefore comes from standing still, and comparing A with B is not a comparison of ways of walking.
   *Correction (same day):* an earlier version of this note said that B does not walk at all. That was wrong. BT1 only commands forward motion;
   `scripts/evaluate_directions.py` shows that B does walk backward (see E3 in `EXPERIMENT_GAPS.md`).
2. **With all readings frozen, a walking A policy falls within about 1.2 s (median)** and 87-95% fall within 5 s. This is the time scale a Borrowed Time estimate would have to predict.
3. **Which sensor matters depends on the motion.** Standing still, freezing the joints costs almost nothing (3% falls), while freezing the IMU makes 67% fall. When walking, losing either one is about equally bad.
4. **Slower is not uniformly safer.** With everything frozen, A lasts longest when standing (2.5 s), but lasts longer at 1.0 m/s (1.75 s) than at 0.5 m/s (1.42 s).
5. The formal BT1 decision needs BT1c (different gaits at the same speed). Comparing A and B does not count, because B stands still under these commands.

### BT1a and BT1b repeated at 1,500 iterations (2026-12-29)

Methods A, B and C1 (B + last 8 actions) trained for 1,500 iterations in E2, same protocol (stage `bt1_1500`).
Data: `docs/data/bt1_freeze_1500.csv.gz`, `docs/data/bt1_freeze_1500_summary.csv`. Figure: `docs/figures/bt1_freeze_1500.png`.

RMST (of 5 s), mean ± std over training seeds:

| Frozen | Method | 0 m/s | 0.5 m/s | 1.0 m/s |
|---|---|---|---|---|
| All | A | 2.40 ± 0.07 s | 2.87 ± 0.29 s | 2.86 ± 0.32 s |
| All | B | 2.70 ± 0.31 s | 3.14 ± 0.33 s | 2.64 ± 0.18 s |
| All | C1 | 2.17 ± 0.36 s | 2.90 ± 0.55 s | 2.52 ± 0.46 s |
| IMU | A | 2.90 ± 0.08 s | 2.16 ± 0.06 s | 1.68 ± 0.06 s |
| IMU | B | 2.86 ± 0.61 s | 2.82 ± 0.46 s | 2.63 ± 0.35 s |
| IMU | C1 | 2.24 ± 0.26 s | 2.42 ± 0.33 s | 2.30 ± 0.33 s |
| Joints | A | 4.59 ± 0.30 s | 1.76 ± 0.07 s | 1.47 ± 0.06 s |
| Joints | B | 4.76 ± 0.17 s | 3.10 ± 0.88 s | 3.33 ± 1.57 s |
| Joints | C1 | **4.97 ± 0.02 s** | **4.93 ± 0.06 s** | **5.00 ± 0.00 s** |

**Findings.**
1. **All three now walk at the commanded speed** (B 0.48 and 1.00 m/s, C1 0.52 and 1.03 m/s), so finding 1 above no longer applies. B and C1 step faster than A (19 and 20 touchdowns per second at 1.0 m/s, against 13).
2. **With everything frozen, the three last about equally long** (2.5-2.9 s at 1.0 m/s). Latency training does not buy survival under a full freeze.
3. **C1 is almost immune to frozen joint readings.** It stays up for the whole 5 s in 97-100% of cases, at every speed and in every seed; A falls in 99% of cases at 0.5 and 1.0 m/s.
   Likely reason (an interpretation, not tested): the last 8 actions are the joint targets that the PD controller tracks, so they carry most of what the frozen joint readings no longer give.
   The protocol never freezes the action history, because the controller knows its own actions. **This is a caveat for every later BT experiment:** an input the controller computes itself cannot go stale, and a policy with such an input has an internal model that lowers the cost of losing a sensor.
4. With the IMU frozen while walking, B and C1 last longer than A (2.6 and 2.3 s against 1.7 s at 1.0 m/s). B varies a lot between seeds with the joints frozen (1.6-4.7 s).
5. A was evaluated in both `bt1c_1500` and `bt1_1500`. The RMST of the same checkpoints differed by 0.02 s on average and 0.09 s at most.

### Result of BT1c at 1,500 iterations (2026-12-29): the gait matters, but no gait is best everywhere

The 300-iteration result below did not hold up. The same three gaits and Method A were retrained for 1,500 iterations, 3 seeds each (stage `bt1c_1500`), with the same freeze protocol.
Data: `docs/data/bt1_freeze_gait_1500.csv.gz` (one row per robot, Method A included), `docs/data/bt1_freeze_gait_1500_summary.csv`,
`docs/data/bt1_freeze_gait_1500_decision.csv`, `docs/data/bt1_gait_cost_1500.csv`. Figure: `docs/figures/bt1_freeze_gait_1500.png`.

All readings frozen, command 1.0 m/s (mean ± std over training seeds):

| Gait | Speed walked | Body height | Stance width | Touchdowns/s | RMST (of 5 s) | Fell within 5 s |
|---|---|---|---|---|---|---|
| A (official rewards) | 1.02 m/s | 0.38 m | 0.12 m | 13.2 | **2.85 ± 0.28 s** | 58% |
| Low body | 1.00 m/s | 0.29 m | 0.20 m | 11.4 | 2.02 ± 0.57 s | 85% |
| Long steps | 1.01 m/s | 0.38 m | 0.15 m | 9.2 | 2.68 ± 0.26 s | 65% |
| Short steps | 1.01 m/s | 0.38 m | 0.11 m | 13.0 | 2.84 ± 0.24 s | 58% |

Survival of the low-body gait divided by that of A, mean over seeds:

| Command | All frozen | IMU frozen | Joints frozen |
|---|---|---|---|
| 0 m/s | **1.69** | 1.13 | 1.06 |
| 0.5 m/s | 0.92 | **1.64** | **1.72** |
| 1.0 m/s | **0.71** | **2.34** | **1.58** |

**Decision.** Under the rule as written, BT1 now **passes in only 2 of 9 conditions** (standing with everything frozen, and 1.0 m/s with the IMU frozen), against 8 of 9 at 300 iterations; the strict version passes in 1.
The stop condition of the plan, "all ways of walking last about equally long", is not met either: with one sensor group frozen while walking, the low body lasts 1.6-2.3 times as long as A.

**What changed.**
- **The default gait improved most.** With everything frozen at 1.0 m/s, A lasts 2.85 s instead of 1.75 s. The low body got worse (2.02 instead of 4.14 s) and now varies much more between seeds (1.6-2.7 s).
- **The low body is no longer nearly free.** It needs 45% more mechanical power than A and 36% more squared torque, more in every seed (table below).
- **Short steps no longer differ from A** at 1.0 m/s (13.0 vs 13.2 touchdowns per second). Only the low-body and long-step variants are distinct gaits at this budget.

**Reading (an interpretation made after seeing the results).** Which gait lasts longest depends on what is missing. A low body helps when one sensor group still works and when standing,
and hurts when everything is lost at speed. A fixed "always walk low" baseline is therefore weaker and more expensive than it looked at 300 iterations,
which leaves more room for a policy that changes its gait according to what is missing. BT1 does not test such switching; that is BT3.

**What does each gait cost?** Normal evaluation (random commands, pushes, official noise), 3 training seeds x 3 evaluation seeds.

| Gait | Fall 0 ms | Velocity error 0 ms | Mechanical power | Sum of squared torques | Fall 40 ms |
|---|---|---|---|---|---|
| A | 0.7 ± 0.5% | 0.083 m/s | 47.3 ± 0.7 W | 205 ± 9 Nm^2 | 71.0 ± 7.8% |
| Low body | 0.7 ± 0.4% | **0.065 m/s** | 68.7 ± 4.4 W | 279 ± 12 Nm^2 | **23.8 ± 4.0%** |
| Long steps | 1.2 ± 0.3% | 0.095 m/s | 49.3 ± 0.7 W | 212 ± 12 Nm^2 | 79.4 ± 5.8% |
| Short steps | 0.9 ± 0.3% | 0.087 m/s | 49.6 ± 2.2 W | 212 ± 13 Nm^2 | 81.7 ± 17.7% |

The low body still tracks best and tolerates 40 ms of latency far better, which it was never trained on.

### Result of BT1c at 300 iterations (2026-12-28), superseded by the result above

Three gait variants of Method A, 3 training seeds each, 300 iterations, same freeze protocol as above (stage `bt1c`; configs `gait_low`, `gait_long_steps`, `gait_short_steps`).
They are compared with Method A (`baseline`, same seeds and protocol). Data: `docs/data/bt1_freeze_gait.csv.gz` (Method A rows are in `bt1_freeze_ab.csv.gz`),
`docs/data/bt1_freeze_gait_summary.csv`, `docs/data/bt1_freeze_gait_decision.csv`. Figure: `docs/figures/bt1_freeze_gait.png`.

All readings frozen, command 1.0 m/s (mean ± std over training seeds):

| Gait | Speed walked | Body height | Stance width | Touchdowns/s | RMST (of 5 s) | Fell within 5 s |
|---|---|---|---|---|---|---|
| A (official rewards) | 0.99 m/s | 0.34 m | 0.15 m | 19.6 | 1.75 ± 0.29 s | 87% |
| Low body (`gait_low`) | 1.01 m/s | 0.25 m | 0.22 m | 22.7 | **4.14 ± 0.43 s** | **25%** |
| Long steps | 1.08 m/s | 0.35 m | 0.17 m | 14.2 | 1.87 ± 0.03 s | 86% |
| Short steps | 0.98 m/s | 0.35 m | 0.16 m | 18.3 | 1.58 ± 0.12 s | 92% |

**Decision.** Under the rule as written above, BT1 **passes in 8 of 9 conditions** (3 speeds x 3 frozen groups): the low-body gait is best in every training seed and
lasts 1.6-3.4 times as long as the worst gait of that seed. The exception is standing still with only the joints frozen, where no gait falls.
The first version of `analyze_freeze.py` coded a stricter rule (the same *worst* gait in every seed). It passes in only 1 of 9, because the other three gaits are
too close to each other to keep their order. This difference was noticed after seeing the results; both are reported in the decision file.

**Caveats.**
- The low-body gait changes several things at once (height, stance width, step rate). Which one matters is not yet known.
- At 0.5 m/s the low-body gait walks slower (0.42 m/s instead of 0.51 m/s); only the 1.0 m/s row is well matched in speed.
- The cost of the low-body gait with fresh data is small on flat ground; see the next table. Foot clearance on rough terrain and motor heating are not measured.
- Simulation only, flat ground, 300 training iterations, frozen readings rather than realistic dropouts.

**What does the low-body gait cost?** Normal evaluation (random commands, pushes, official noise), 3 training seeds.
The 0 ms columns use 3 evaluation seeds (`docs/data/bt1_gait_cost_power.csv`); the 40 ms column uses 1 (`docs/data/bt1_gait_cost_latency.csv`).

| Gait | Fall 0 ms | Velocity error 0 ms | Mechanical power | Sum of squared torques | Fall 40 ms |
|---|---|---|---|---|---|
| A | 11.8 ± 4.5% | 0.164 m/s | 84.2 ± 3.8 W | 295 ± 11 Nm^2 | 69.9% |
| Low body | **2.3 ± 0.8%** | **0.109 m/s** | 93.5 ± 1.7 W | 331 ± 8 Nm^2 | **9.0%** |
| Long steps | 5.4 ± 1.4% | 0.135 m/s | 78.2 ± 4.8 W | 269 ± 16 Nm^2 | 56.4% |
| Short steps | 10.2 ± 4.6% | 0.164 m/s | 82.7 ± 5.0 W | 286 ± 7 Nm^2 | 66.7% |

The low-body gait needs about 11% more mechanical power and 12% more squared torque than A, and is better on every other measure, including latency it was never trained on.

**Consequence for the proposal (at 300 iterations).** Always walking low looked like a strong and very simple baseline that the proposal does not list, and BT3 still has to beat it.
At 1,500 iterations it costs 45% more power and is the worst gait under a full freeze at speed (see above).

## BT2. Can the remaining time be predicted?

- **Data.** Rollouts from BT1 plus freezes from more states. Split by episode and by training seed, so that near-identical states never appear in both training and test sets.
- **Model.** Start with a small recurrent network that outputs the probability of still standing after each time step.
- **Compare with.** A constant, speed only, and speed plus body tilt.
- **Metrics.** Calibration at the 95% level, prediction error on uncensored falls, and how often the prediction is too optimistic. Too optimistic is the dangerous direction and is reported separately.

## BT3. Can the policy last longer?

| Baseline | Purpose |
|---|---|
| Standard policy that reuses the last reading | Current default |
| Delay and dropout randomization with memory | Strongest simple alternative |
| Time-stamped input, no estimate | Shows whether the estimate adds anything |
| Rule: slow down and stop when data is old | The method must beat this |
| Always use the low-body gait (added after BT1) | Simple; lasts longer when one sensor group is lost, but costs 45% more power. The method must beat this too |
| TARC-style variable action duration | Closest published work |

- **Metrics.** Fall rate, safe walking time after the interruption, average speed, and unnecessary stops.
- **Fairness.** Same training budget and seeds. Compare fall rates at similar average speed, otherwise walking slowly wins by default.
- **After training.** Repeat the BT2 calibration check, because the new policy changes the time to fall.

## BT4. Asynchronous and delayed data

Different rates for IMU and joints, random delay, and random drops, first one at a time and then combined. One policy is used for all cases, without retraining. Control stays at 50 Hz.

## BT5. Unseen conditions

Longer delays and interruptions than in training, payload, friction, and rough terrain. Change one factor at a time. Report where calibration fails instead of only the average.

## BT6. Hardware

- Freeze data in software only. The robot's own low-level protection and the emergency stop stay active at all times.
- Use a tether and mats. Start with standing, then low speed and short interruptions, and increase one factor at a time.
- Compare the predicted and the measured order of conditions first, and absolute times second.
- Needs lab approval and a robot that accepts joint commands.

## Rules for every experiment

- At least 3 training seeds; report all of them, including failed runs.
- Fix the decision rule before looking at the results.
- Record commit hash, exact command, seeds, Isaac Lab version, and training time.
- Commit the per-robot results behind every figure.
