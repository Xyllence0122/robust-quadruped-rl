# Status and Handoff

Sessions: 2026-12-28 to 2026-12-29. Branch: `docs/lab-application` (not merged into `main`).
Last queue: `e2 bt1c_1500 bt1_1500 e6 e4 e8`, started 2026-12-29 04:37, finished 14:40, log `results/raw/queue3.log`. Every stage of `run_missing_experiments.sh` is done and committed. Nothing is running.

## Resume here

On the Ubuntu machine, in the main clone:

```bash
cd ~/RL/robust-quadruped-rl
git switch docs/lab-application && git pull
# nothing is queued; to run a stage again (for example STAGE=e8):
nohup scripts/run_missing_experiments.sh STAGE > results/raw/queue4.log 2>&1 &
tail -f results/raw/queue4.log
```

- Training runs that already finished are skipped, for example all 9 runs of `e2`. A half-finished run is deleted and started again.
- Jobs run one after another. The machine must stay on and must not suspend.
- A finished stage is not skipped as a whole: its training runs are skipped, its evaluation runs again.

| Stage | What | Rough time |
|---|---|---|
| `e2` | Done 2026-12-29 06:57 | 2.3 h |
| `bt1c_1500` | Done 2026-12-29 09:50 | 2.9 h |
| `bt1_1500` | Done 2026-12-29 09:58 | 8 min |
| `e6` | Done 2026-12-29 10:30 | 32 min |
| `e4` | Done 2026-12-29 11:19 | 48 min |
| `e8` | Done 2026-12-29 14:40; rough terrain, seed 42 only | 3.4 h (3.8-5.0 s per iteration, 3 GB of GPU memory) |

After each stage: copy the CSV files to `docs/data/`, write the result into `EXPERIMENT_GAPS.md` or `EXPERIMENT_PLAN.md`, and commit.

## Where each experiment stands

| Experiment | Status | Main finding |
|---|---|---|
| E0 raw data | Done | Every figure can be checked from `docs/data/` |
| E1 fewer falls at 20 ms than at 0 ms | Done | Not evaluation order, noise, or pushes. Gone at 1,500 iterations (3 seeds) |
| E2 longer training | Done | B was under-trained. At 1,500 iterations it tracks almost like A, falls in 1% of episodes at 80 ms, and needs 27% more power. C1 needs no extra power and falls less at 160 ms |
| E3 history | Done at 300 iterations | Action history helps in part; C2 and C3 stand still |
| E4 parallelism, 3 seeds | Done | The first-pass result holds: performance drops at 12 steps per robot or fewer |
| E5 noise-free baseline | Done | The official noise protects against latency: 70% against 93% falls at 40 ms |
| E6 noise and dropout | Done | Latency training also protects against noise and dropout never seen in training. At 75% dropout: A 100%, B 46%, C1 17% falls |
| E7 mini PPO | Done | Treating the time limit as a termination breaks learning: −987 against −125 |
| E8 rough terrain | Done, 1 seed | Falls as on flat ground: A fails at 40 ms, B holds up to 80 ms. Without delay B tracks worse (0.19 against 0.11 m/s) and was still improving: probably under-trained |
| BT1a/b sensor freeze | Done at 300 and 1,500 iterations | At 1,500, A, B, C1 last 2.5-2.9 s with everything frozen at 1.0 m/s. C1 is almost immune to frozen joints (action history) |
| BT1c gaits | Done at 300 and 1,500 iterations | At 1,500 no gait is best everywhere: low body lasts 2.3 times longer with the IMU frozen, 30% less with everything frozen, and costs 45% more power. Decision rule passes in 2 of 9 conditions |
| BT2-BT6 | Not started | |

## What changed in our understanding

1. **300 iterations are not enough.** This is the most important lesson of the session. Retrained at 1,500, the main conclusions of the latency study, E3, the E1 anomaly and BT1c all changed. On rough terrain even 1,500 is probably not enough for B (E8).
2. **Fall rate alone misleads.** A policy that stands still does not fall. Always report the velocity reached (`scripts/evaluate_directions.py`).
3. **Standing still scores a velocity error of about 0.75 m/s** under the official commands. Use it as the reference for "does not walk".
4. **Tolerating latency is not the same as surviving a freeze.** At 1,500 iterations B handles 80 ms well but does not outlast A when all readings freeze (3 seeds).
5. **Inputs the controller computes itself never go stale.** With the last 8 actions as input, frozen joint readings barely matter. Every freeze experiment has to state which inputs can freeze.

## Corrections made during the session

- "Method B does not walk" (commit `493bbe5`) was wrong. It walks backward, not forward, and only because of too little training. Corrected in `a5e3690` and in this commit.
- `evaluate_checkpoints.py` gave the critic the wrong observation group, which crashed on history policies. Fixed in `db47417`.
- The first freeze analysis counted falls later than the 5 s horizon. Fixed before the results were committed; `analyze_freeze.py` censors them.
- `analyze_freeze.py` first coded a stricter BT1c rule than the written one. Both are reported.

## Open questions for the next session

1. Answered (E2): seeds 43 and 44 confirm that B matches A at 1,500 iterations. The report is rewritten around it.
2. Answered (BT1c at 1,500): only in 2 of 9 conditions, and it costs 45% more power. Which gait is best depends on which readings are missing.
3. Always walking low is not free (45% more power) and fails under a full freeze at speed. Can a policy switch gaits according to which readings are missing (BT3)?
4. Questions 1 and 2 are answered, so the proposal can now be judged.
5. Is B under-trained on rough terrain (E8)? A 3,000-iteration run takes about 3.3 h at 4 s per iteration; seeds 43 and 44 would add 2 x 1.6 h at 1,500 iterations.

## Reproducibility record

| Item | Value |
|---|---|
| Isaac Lab | 3.0.0 (commit `e3f7d9f`), Newton physics |
| PyTorch | 2.11.0 + CUDA 13.0 |
| GPU | RTX 4060 Laptop, 8 GB |
| Training code | `a18dd83`; training behavior unchanged since |
| Training seeds | 42, 43, 44; rough terrain 42 only |
| Training time | about 3.5 min for 300 iterations, about 18 min for 1,500; rough terrain about 1.6 h for 1,500 |
| Failed runs | No training run failed. One evaluation (E3) crashed and was repeated |
| Tests | 52 passing (`uv run pytest`) |

Checkpoints (`logs/`) and raw logs (`results/raw/`) are **only on the Ubuntu disk**, not on GitHub. The evaluation results are in `docs/data/`.
