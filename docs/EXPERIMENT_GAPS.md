# Missing Experiments

What is missing, why it matters, and how to run it on the Ubuntu machine. Results are added under each experiment as it finishes;
`scripts/run_missing_experiments.sh STAGE` runs each stage.
Time estimates scale the measured 3.4 min for 300 iterations with 4,096 robots; they exclude start-up and evaluation.

| # | Experiment | Status (2026-12-29) |
|---|---|---|
| E0 | Save the raw results behind the current figures | Done |
| E1 | Explain the lower fall rate at 20 ms | Done: a property of under-trained policies; gone at 1,500 iterations |
| E2 | Train A, B, and C1 longer | Done: the latency-trained policies were under-trained; at 1,500 iterations they track like A |
| E3 | History and action-history policy (Method C) | Done at 300 iterations; C1 also at 1,500 (E2) |
| E4 | Parallelism sweep with 3 seeds | Done: the first-pass result holds |
| E5 | Truly clean baseline (no observation noise) | Done |
| E6 | Sensor noise and dropout | Done: latency training also protects against noise and dropout; action history most |
| E7 | Mini PPO ablations and evaluation script | Done |
| E8 | Rough terrain | Done (1 training seed): falls as on flat ground; B tracks worse without delay and was still improving |

Resume everything that is left with one command, see [`STATUS.md`](STATUS.md).

## Setup

The commands below are the original plan with a separate worktree. The experiments were in fact run in the main clone with this branch checked out,
where the old checkpoints already are, so `REPO` and `OLD` are the same folder.

```bash
git fetch origin
git worktree add ../rqrl-lab docs/lab-application
cd ../rqrl-lab
export REPO="$PWD"
```

`logs/` and `results/raw/` are ignored by Git, so earlier checkpoints stay in the original clone. Point to them with:

```bash
export OLD="$HOME/path/to/robust-quadruped-rl"   # edit this
```

Run Isaac Lab commands from `~/IsaacLab`.

## E0. Save the raw results

**Why.** The figures cannot be checked from a fresh clone, because the CSV files behind them were never committed.
The exact evaluation command behind `docs/figures/latency.png` was not recorded either.

```bash
mkdir -p "$REPO/docs/data"
cp "$OLD/results/raw/latency_training/eval.csv"   "$REPO/docs/data/latency_training_eval.csv"
cp "$OLD/results/raw/parallelism_sweep/eval.csv"  "$REPO/docs/data/parallelism_sweep_eval.csv"
for f in "$OLD"/results/raw/latency/eval_*.csv; do cp "$f" "$REPO/docs/data/latency_$(basename "$f")"; done
```

**Done when.** The three data sets are committed, the README tables match them, and the `latency.png` command is written down.

## E1. Lower fall rate at 20 ms than at 0 ms

**Why.** Method A falls in 12.1% of episodes at 0 ms but less at 20 ms, and the sweep policies show the same direction.
More latency should not help. `run_latency_training.sh` always evaluates 0 ms first, so evaluation order is one possible cause.

```bash
cd ~/IsaacLab
RUNS="$OLD/logs/latency/baseline_s42 $OLD/logs/latency/baseline_s43 $OLD/logs/latency/baseline_s44"
# reversed order
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 8 4 2 1 0 \
    --seeds 1000 1001 1002 --out "$REPO/results/raw/order/reversed.csv" $RUNS
# same condition repeated
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 0 0 1 1 1 \
    --seeds 1000 --out "$REPO/results/raw/order/repeated.csv" $RUNS
```

**Read the result.**
- The gap follows the order: the evaluation has a bug. Fix it and redo every latency table.
- The gap stays at 20 ms across evaluation seeds: it is a property of these policies. Look at gait and commanded speed.
- The gap disappears with more seeds: it was noise.

**Done when.** One of these three is supported by data. Do this before E2, because every later result uses the same script.

**Result (2026-12-28): Done. Not an evaluation bug and not noise; it is a property of these policies.**
Data: `docs/data/e1_order_reversed.csv`, `docs/data/e1_order_repeated.csv`.

| Check | 0 ms fall rate | 20 ms fall rate |
|---|---|---|
| Original order (0 ms first), eval seed 1000, mean of 3 policies | 12.1% | 7.4% |
| Reversed order (160 ms first), eval seeds 1000-1002, mean of 9 | 11.8 ± 3.2% | 7.5 ± 2.5% |
| Same condition repeated 3 times, eval seed 1000 | 11.7% | 7.3% |

- Reversing the order changes each number by at most 2.5 percentage points, and the gap keeps its sign in 9 of 9 (policy, eval seed) pairs.
- Repeating one condition changes the fall rate by about 1 percentage point (GPU simulation is not bit-exact), much less than the gap.
- Velocity error is lower at 0 ms (0.165 vs 0.188 m/s), so the 20 ms policy is not simply tracking better.
- **Follow-up: neither the noise nor the pushes explain it.** With pushes turned off the fall rates are 12.2% (0 ms) and 7.0% (20 ms), against 11.8% and 7.5% with pushes (stage `e1b`, `docs/data/e1_no_push.csv`). With the observation noise turned off the gap also stays (E5).
- So most falls at 0 ms are caused by the gait itself, not by a disturbance. Why one step of delay reduces them is **still open**; the next check would be when in the episode and under which commands the robots fall.
- **Update after E2: the anomaly belongs to the under-trained policies.** After 1,500 iterations A falls in 0.7% of episodes at 0 ms and 1.8% at 20 ms, more at 20 ms in 9 of 9 pairs of training and evaluation seed. Its mechanism at 300 iterations was not studied further.

## E2. Train A and B longer

**Why.** Method B tracks about 4x worse than A without latency. Either B learned a conservative gait, or 300 iterations are too few for the harder problem.

```bash
cd ~/IsaacLab
for s in 42 43 44; do for m in baseline randomized_latency; do
  uv run --no-sync python "$REPO/scripts/train.py" --config "$REPO/configs/$m.yaml" --seed $s \
      --max_iterations 1500 --log_root "$REPO/logs/latency_1500"
done; done
ls "$REPO/logs/latency_1500/baseline_s42"   # confirm the name of the last checkpoint
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --checkpoint model_1499.pt \
    --delay_steps 0 1 2 4 8 --seeds 1000 --out "$REPO/results/raw/latency_1500/eval.csv" \
    "$REPO"/logs/latency_1500/*_s4?
```

**Read the result.** If B's error at 0 ms approaches A's, it was under-trained. If it stays high while the reward curve is flat, the trade-off is real for this observation set, and E3 is the next test.

**Done when.** All 6 runs are evaluated and reported, including any that fail. (Extended after E3: C1 is trained too, 9 runs in total.)

**Result (2026-12-29): Done. The latency-trained policies were under-trained; with 1,500 iterations they track as well as A.**
Stage `e2`, 9 runs of about 17 min each. Data: `docs/data/e2_latency_1500.csv` (3 training seeds x 3 evaluation seeds, 1,024 episodes each),
`docs/data/e2_directions_iter1500.csv`. Figure: `docs/figures/latency_1500.png` (`scripts/plot_latency_training.py --csv results/raw/latency_1500/eval.csv --name latency_1500 --iterations 1500`).

| 1,500 iterations | Fall 0 ms | 20 ms | 40 ms | 80 ms | 160 ms | Velocity error 0 ms | 80 ms | 160 ms | Power 0 ms |
|---|---|---|---|---|---|---|---|---|---|
| A | 0.7 ± 0.6% | 1.8 ± 0.5% | 70.5 ± 7.6% | 100% | 100% | 0.082 | 0.704 | 0.782 | 47 ± 1 W |
| B | 0.4 ± 0.3% | 0.2 ± 0.1% | 0.3 ± 0.2% | 1.0 ± 0.2% | 95.9 ± 1.4% | 0.086 | 0.112 | 0.529 | 60 ± 7 W |
| C1 | 0.5 ± 0.2% | 0.2 ± 0.2% | 0.4 ± 0.1% | 1.0 ± 0.6% | 63.9 ± 12.8% | 0.086 | 0.092 | 0.339 | 48 ± 3 W |

Commanded 0.8 m/s in 8 directions, all nine policies reach 0.92-1.05 of the commanded speed in every direction.

- **Inside the training range, latency randomization costs almost no tracking.** Without latency B's velocity error is 0.086 against 0.082 m/s for A; per seed the difference is +0.001, −0.001 and +0.009 m/s.
- **It costs mechanical power.** B needs more than A without latency in every seed (60 vs 46, 67 vs 47, 53 vs 48 W). C1 does not (51, 46, 45 W).
- **Action history helps outside the training range.** At 160 ms C1 falls less often than B in every seed (by 45, 31 and 20 percentage points) and tracks better (0.34 vs 0.53 m/s). Inside 0-80 ms both fall equally rarely; C1 tracks slightly better at 80 ms in every seed.
- The trade-off in the 300-iteration table, the E3 verdict on C1, and the E1 anomaly all came from under-training.
- The 1,500-iteration curves were not checked for convergence. Rewards at the end: A 32.7-33.8, B 28.9-29.9, C1 26.0-29.8; the rewards of the methods are not directly comparable, because the delay changes what the policy can achieve.

## E3. History policy (Method C)

**Why.** Delay theory says the actions taken since the last observation are needed to recover the state. The policy currently receives only the previous action.

**Needs code.** A history buffer in `DelayedObsEnv`, with a config option and unit tests for reset handling.

| Variant | Actor input |
|---|---|
| B | Delayed observation (current setup) |
| C1 | B + last 8 actions |
| C2 | B + last 8 delayed observations |
| C3 | Both |

**Done when.** Each variant has 3 seeds on the same latency grid, with the same number of training iterations.
**Hypothesis.** C1 recovers most of the tracking lost by B. If it does not, missing action history is not the main cause.

**Result at 300 iterations (2026-12-28): Done, but every latency-trained policy is under-trained.** Stages `e3` and `e3eval`; configs `history_actions` (C1), `history_obs` (C2), `history_both` (C3).
Data: `docs/data/e3_history_eval.csv` (3 training seeds x 3 evaluation seeds), `docs/data/e3_directions_iter300.csv`.

| Method | Fall 0 ms | Fall 40 ms | Fall 80 ms | Fall 160 ms | Velocity error 0 ms | Velocity error 80 ms |
|---|---|---|---|---|---|---|
| A | 12.3 ± 3.6% | 69.1 ± 3.2% | 99.9% | 100% | 0.166 | 0.694 |
| B | 23.9 ± 10.1% | 23.2 ± 13.4% | 30.8 ± 12.9% | 86.3 ± 4.0% | 0.637 | 0.599 |
| C1: + 8 actions | 17.9 ± 3.5% | 19.6 ± 7.8% | 25.0 ± 5.4% | 78.5 ± 5.3% | 0.436 | 0.445 |
| C2: + 8 delayed readings | 3.6 ± 2.9% | 4.1 ± 2.2% | 7.3 ± 3.1% | 67.0 ± 12.3% | 0.747 | 0.750 |
| C3: both | 2.4 ± 1.4% | 2.4 ± 2.1% | 4.5 ± 4.6% | 51.8 ± 20.1% | 0.747 | 0.751 |

**A robot that never moves scores a velocity error of about 0.75 m/s** under these commands. The low fall rates of C2 and C3 are not robustness: they stand still.
To see who walks, each policy was commanded 0.8 m/s in 8 directions (no pushes, no latency). Velocity reached divided by velocity commanded, range over the 3 seeds:

| Method | Forward | Left / right | Backward |
|---|---|---|---|
| A | 0.97-1.11 | 0.98-1.10 | 0.97-1.02 |
| B | 0.01-0.02 | 0.00-0.26 | 0.58-1.13 |
| C1 | 0.00-0.01 | 0.44-0.96 | 1.06-1.14 |
| C2, C3 | 0.00 | 0.00 | 0.00 |

- After 300 iterations B walks only backward, and C1 backward and sideways. None of the latency-trained policies walks forward.
- C1 beats B in velocity error in every pair of seeds, but recovers only about 43% of the tracking lost by B at 0 ms, so the hypothesis ("most") is not supported at this budget.
- The larger inputs of C2 and C3 make learning slower, not better, within 300 iterations.
- Fall rate alone is misleading here. It has to be reported together with the velocity actually reached.
- C1 is trained for 1,500 iterations together with A and B in E2, to separate missing information from too little training. C2 and C3 are not.
- **Update after E2.** With 1,500 iterations B loses almost no tracking, so there is nothing left for C1 to recover inside the training range. Action history still pays off: C1 needs less power than B and falls less often at 160 ms.

## E4. Parallelism sweep with 3 seeds

```bash
"$REPO/scripts/run_parallelism_sweep.sh" 43 512 2048 4096 8192 16384
"$REPO/scripts/run_parallelism_sweep.sh" 44 512 2048 4096 8192 16384
```

**Needs code.** `plot_parallelism_sweep.py` stores one curve per robot count, so extra seeds overwrite each other. It has to average over seeds first.
**Done when.** The table reports mean and standard deviation over seeds 42, 43, and 44.

**Result (2026-12-29): Done. The single-seed result holds.** Stage `e4`. Data: `docs/data/parallelism_sweep_eval.csv` (seed 42), `docs/data/parallelism_sweep_eval_s43_s44.csv`, `docs/data/parallelism_sweep_runs.csv`.

| Robots × steps per robot | Fall rate | Velocity error (m/s) | Training time |
|---|---|---|---|
| 512 × 192 | 11.2 ± 3.2% | 0.162 ± 0.005 | 8.3 min |
| 2,048 × 48 | 10.6 ± 2.9% | 0.157 ± 0.014 | 4.2 min |
| 4,096 × 24 (official) | 9.6 ± 2.6% | 0.156 ± 0.005 | 3.4 min |
| 8,192 × 12 | 17.6 ± 0.5% | 0.325 ± 0.104 | 3.2 min |
| 16,384 × 6 | 36.2 ± 16.3% | 0.663 ± 0.067 | 3.2 min |

- Up to 4,096 robots the three settings are within one standard deviation of each other; the policy degrades once each robot collects 12 steps or fewer per update.
- 16,384 × 6 varies a lot between seeds (fall rates 18%, 43% and 48%).

## E5. Truly clean baseline

**Why.** The official task adds uniform observation noise by default, and `train.py` does not turn it off. Method A is therefore "official noise, no latency", not noise-free.

**Needs code.** A config key that sets the policy group's `enable_corruption` to false, for training and for evaluation.
**Done when.** Noise-free and official baselines (3 seeds each) are compared under both evaluation settings.

**Result (2026-12-28): Done.** Config `configs/clean.yaml` (`obs_noise: false`), stage `e5`.
Data: `docs/data/e5_eval_official_noise.csv`, `docs/data/e5_eval_no_noise.csv`. 3 training seeds x 3 eval seeds; ± is the std over training seeds.

| Policy | Noise at evaluation | Fall 0 ms | Fall 20 ms | Fall 40 ms | Velocity error 0 ms |
|---|---|---|---|---|---|
| A (official noise in training) | official | 11.6 ± 3.6% | 7.0 ± 2.9% | 69.8 ± 3.3% | 0.165 m/s |
| A | none | 12.9 ± 4.0% | 8.0 ± 2.6% | 71.0 ± 3.4% | 0.184 m/s |
| Clean (no noise in training) | official | 9.6 ± 2.5% | 10.6 ± 5.1% | 93.3 ± 3.1% | 0.141 m/s |
| Clean | none | 12.1 ± 4.9% | 10.4 ± 5.0% | 93.5 ± 2.8% | 0.160 m/s |

- **The official noise protects against latency.** At 40 ms the policy trained with noise falls in 70% of episodes, the noise-free one in 93%, with the same spread over seeds.
- Without latency the two baselines are within one standard deviation of each other. The noise is not what makes A fall at 0 ms.
- A keeps its lower fall rate at 20 ms when the noise is turned off at evaluation, so the noise does not explain the E1 gap either.
- Method A in the report should be described as "official noise, no latency" (it was already). The clean baseline is a weaker reference for latency studies.

## E6. Sensor noise and dropout

**Needs code.** Two modules next to `corruptions/latency.py`, with tests like `tests/test_latency.py`.
Added noise must be defined relative to the official noise that is already present. Decide first whether base linear velocity may be dropped, since it cannot be measured directly on a real robot.
**Done when.** Each corruption is swept alone before any combination.

**Result (2026-12-29): Done.** Stage `e6`, the 15 policies of E3 (300 iterations) and the 9 of E2 (1,500 iterations), 1 evaluation seed with 1,024 episodes per policy and level.
*Noise* is extra uniform noise per observation term, in multiples of that term's official noise range, on top of the official noise.
*Dropout* loses the IMU group (base linear and angular velocity, gravity) and the joint group (positions, velocities) independently, each with probability *p* per control step; the last reading is kept.
Base linear velocity is dropped together with the IMU, because a real robot estimates it from the IMU and the legs. No policy was trained with extra noise or dropout.
Data: `docs/data/e6_noise_1500.csv`, `docs/data/e6_dropout_1500.csv`, `docs/data/e6_noise_300.csv`, `docs/data/e6_dropout_300.csv`.

1,500 iterations, fall rate (mean ± std over training seeds) and velocity error in m/s:

| Extra noise | A | B | C1 |
|---|---|---|---|
| 0 | 0.8%, 0.082 | 0.4%, 0.085 | 0.5%, 0.086 |
| 2x | 0.5%, 0.101 | 0.4%, 0.104 | 0.5%, 0.098 |
| 4x | 18.2 ± 6.9%, 0.203 | 3.2 ± 1.2%, 0.172 | **1.1 ± 0.3%, 0.134** |
| 8x | 99.8%, 0.675 | 90.6 ± 2.2%, 0.517 | **64.5 ± 10.2%, 0.348** |

| Dropout | A | B | C1 |
|---|---|---|---|
| 25% | 0.9%, 0.092 | 0.4%, 0.090 | 0.4%, 0.088 |
| 50% | 36.8 ± 4.5%, 0.197 | 0.8 ± 0.2%, 0.102 | 0.7 ± 0.5%, 0.094 |
| 75% | 100%, 0.606 | 45.8 ± 9.3%, 0.231 | **17.1 ± 3.0%, 0.152** |
| 90% | 100%, 0.751 | 99.5%, 0.567 | 99.2%, 0.475 |

- **Latency training also protects against corruptions it never saw.** With the last reading kept, dropout is a random delay: a reading is on average 1 step (20 ms) old at 50%, 3 steps (60 ms) at 75%, and 9 steps (180 ms) at 90%, with a long tail.
  B handles 50% dropout as well as no dropout; A falls in 37% of episodes.
- **Action history helps most when the input is worst.** At 75% dropout C1 falls in 14-19% of episodes against 40-57% for B, and at 8x noise in 57-76% against 88-93%, lower in every seed.
- At 90% dropout every policy falls.
- At 300 iterations the latency-trained policies stand still, so their fall rates are not comparable with A (see E3). A alone: 36.5% falls at 4x noise and 66.1% at 50% dropout, against 18.2% and 36.8% at 1,500 iterations.
- One evaluation seed per level; repeating a condition changed fall rates by about 1 percentage point in E1.

## E7. Mini PPO

- Evaluation script with a deterministic policy (needs code).
- Truncation ablation, which already has a flag:
  `for s in 1 2 3; do uv run python -m mini_ppo.train --run-name trunc_off_s$s --set truncation_bootstrap=false --set seed=$s; done`

**Result (2026-12-28): Done.** `mini_ppo/evaluate.py` runs the deterministic policy (the Gaussian mean) on the same 20 episodes (seeds 10000-10019) for every run.
Data: `docs/data/mini_ppo_eval.csv`. Pendulum-v1, 300k steps, 3 training seeds.

| Run | Changed from the current default | Return (mean ± std over seeds) |
|---|---|---|
| `rewnorm` | none (current default) | -125 ± 4 |
| `trunc_off` | time limit treated as a termination | -987 ± 180 |
| `default` | no reward normalization | -491 ± 300 |
| `no_vclip` | no reward normalization, no value clipping | -838 ± 110 |

Pendulum never terminates; it only stops at 200 steps. Treating that time limit as a terminal state tells the critic that the value drops to zero at step 200,
which it cannot see from the state, so the value targets become inconsistent and learning fails within this budget. This is the case for bootstrapping at truncation in `buffer.py`.
The deterministic returns are better than the training returns in `progress.csv` (-200 for `rewnorm`), because training returns include exploration noise.

## E8. Rough terrain

Only after E1-E3. Registered task: `Isaac-Velocity-Rough-UnitreeGo2`. The latency wrapper has not been tested with height-scan observations.

**Result (2026-12-29): Done, one training seed.** Stage `e8`: `configs/rough_baseline.yaml` and `configs/rough_randomized_latency.yaml`, seed 42, 1,500 iterations, 4,096 robots.
Training took 97 and 98 minutes (3.8-5.0 s per iteration, about 3 GB of GPU memory). A 30-iteration smoke test ran first.
The height scan is delayed together with the other sensor readings: `DelayedObsEnv` leaves only `velocity_commands` and `actions` undelayed.
Evaluation uses the training configuration (`play_mode=False`): each robot starts on a random difficulty level from 0 to 5 of 0-9, one episode per robot,
and the same evaluation seed gives both policies the same terrain patches. Data: `docs/data/e8_rough_eval.csv`, training curves `docs/data/e8_rough_training.csv`.

| Latency | A: falls | B: falls | A: velocity error (m/s) | B: velocity error (m/s) | A: power | B: power |
|---|---|---|---|---|---|---|
| 0 ms | 1.1% | 0.4% | 0.110 | 0.192 | 62 W | 72 W |
| 20 ms | 2.1% | 0.2% | 0.140 | 0.172 | 89 W | 68 W |
| 40 ms | 76.3% | 0.1% | 0.407 | 0.176 | 349 W | 69 W |
| 80 ms | 100% | 1.3% | 0.731 | 0.214 | 796 W | 86 W |
| 160 ms | 100% | 98.1% | 0.803 | 0.627 | 887 W | 393 W |

- Falls follow the flat-terrain pattern (E2): A collapses at 40 ms (flat: 70.5 ± 7.6%), B holds up to 80 ms (flat: 1.0%) and fails at 160 ms (flat: 95.9%).
- Without delay B tracks worse than A, 0.192 against 0.110 m/s. On flat ground at 1,500 iterations the two differed by 0.004 m/s.
  On flat ground all six A and B policies lay between 0.079 and 0.088 m/s, so a gap of 0.08 m/s is unlikely to be seed noise alone; one seed per method cannot show it.
- Training curves (means over 150-iteration windows):

  | Iterations | A: terrain level | B: terrain level | A: tracking reward | B: tracking reward |
  |---|---|---|---|---|
  | 600-749 | 5.35 | 1.82 | 1.115 | 0.757 |
  | 900-1,049 | 5.98 | 3.53 | 1.212 | 0.875 |
  | 1,200-1,349 | 5.89 | 4.80 | 1.282 | 0.983 |
  | 1,350-1,499 | 5.91 | 5.16 | 1.273 | 1.006 |

  A's curriculum level has been flat since iteration 750; B's was still rising at the end. B is therefore probably under-trained on rough terrain at 1,500 iterations,
  as B was on flat ground at 300 (E2). This is an inference from the curves; a longer run (for example 3,000 iterations) and seeds 43-44 would test it.
- Evaluation covers levels 0-5 only. How the policies do on the hardest patches is not measured.

## Record for every run

Commit hash, exact command, seeds, Isaac Lab version, training time, and failed runs.
