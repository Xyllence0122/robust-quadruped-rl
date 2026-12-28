# Status and Handoff

Sessions: 2026-12-28 to 2026-12-29. Branch: `docs/lab-application` (not merged into `main`).
Current queue: started 2026-12-29 04:37 with `e2 bt1c_1500 bt1_1500 e6 e4 e8`, log `results/raw/queue3.log`. Each stage is committed when it ends.

## Resume here

On the Ubuntu machine, in the main clone:

```bash
cd ~/RL/robust-quadruped-rl
git switch docs/lab-application && git pull
nohup scripts/run_missing_experiments.sh bt1c_1500 bt1_1500 e6 e4 e8 > results/raw/queue4.log 2>&1 &   # drop the stages already done
tail -f results/raw/queue4.log
```

- Training runs that already finished are skipped, for example all 9 runs of `e2`. A half-finished run is deleted and started again.
- Jobs run one after another. The machine must stay on and must not suspend.
- If time is short, run only `bt1c_1500`. It decides whether BT1 holds.
- A finished stage is not skipped as a whole: its training runs are skipped, its evaluation runs again.

| Stage | What | Rough time |
|---|---|---|
| `e2` | Done 2026-12-29 06:57 | 2.3 h |
| `bt1c_1500` | 3 gaits x 3 seeds at 1,500 iterations, freeze test, power | 3.5 h |
| `bt1_1500` | Freeze test of A, B, C1 at 1,500 iterations | 15 min |
| `e6` | Noise and dropout sweeps, 300 and 1,500 iterations | 1 h |
| `e4` | Parallelism sweep, seeds 43 and 44 | 1 h |
| `e8` | Rough terrain, seed 42 only | 3.8 h (smoke test: 4.5 s per iteration, 3 GB of GPU memory) |

After each stage: copy the CSV files to `docs/data/`, write the result into `EXPERIMENT_GAPS.md` or `EXPERIMENT_PLAN.md`, and commit.

## Where each experiment stands

| Experiment | Status | Main finding |
|---|---|---|
| E0 raw data | Done | Every figure can be checked from `docs/data/` |
| E1 fewer falls at 20 ms than at 0 ms | Done | Not evaluation order, noise, or pushes. Gone at 1,500 iterations (3 seeds) |
| E2 longer training | Done | B was under-trained. At 1,500 iterations it tracks almost like A, falls in 1% of episodes at 80 ms, and needs 27% more power. C1 needs no extra power and falls less at 160 ms |
| E3 history | Done at 300 iterations | Action history helps in part; C2 and C3 stand still |
| E4 parallelism, 3 seeds | To run | |
| E5 noise-free baseline | Done | The official noise protects against latency: 70% against 93% falls at 40 ms |
| E6 noise and dropout | To run | |
| E7 mini PPO | Done | Treating the time limit as a termination breaks learning: −987 against −125 |
| E8 rough terrain | To run | |
| BT1a/b sensor freeze | Done at 300 iterations | A walking policy falls about 1.2 s (median) after all readings freeze |
| BT1c gaits | Done at 300 iterations, **to be repeated** | Low body lasts 2-3 times longer, but the comparison policies were not converged |
| BT2-BT6 | Not started | |

## What changed in our understanding

1. **300 iterations are not enough.** This is the most important lesson of the session. It affects the latency study, E3, and BT1c.
2. **Fall rate alone misleads.** A policy that stands still does not fall. Always report the velocity reached (`scripts/evaluate_directions.py`).
3. **Standing still scores a velocity error of about 0.75 m/s** under the official commands. Use it as the reference for "does not walk".
4. **Tolerating latency is not the same as surviving a freeze.** At 1,500 iterations B handles 80 ms well but does not outlast A when all readings freeze (1 seed).

## Corrections made during the session

- "Method B does not walk" (commit `493bbe5`) was wrong. It walks backward, not forward, and only because of too little training. Corrected in `a5e3690` and in this commit.
- `evaluate_checkpoints.py` gave the critic the wrong observation group, which crashed on history policies. Fixed in `db47417`.
- The first freeze analysis counted falls later than the 5 s horizon. Fixed before the results were committed; `analyze_freeze.py` censors them.
- `analyze_freeze.py` first coded a stricter BT1c rule than the written one. Both are reported.

## Open questions for the next session

1. Answered (E2): seeds 43 and 44 confirm that B matches A at 1,500 iterations. The report is rewritten around it.
2. Does the low-body gait still last at least 1.5 times longer than the worst gait when all gaits are converged, and what does it really cost?
3. If always walking low stays nearly free on flat ground, where does switching gaits pay off? Rough terrain (E8) is the first candidate.
4. Judge the proposal (is it reasonable, is it enough for a paper) only after 1 and 2.

## Reproducibility record

| Item | Value |
|---|---|
| Isaac Lab | 3.0.0 (commit `e3f7d9f`), Newton physics |
| PyTorch | 2.11.0 + CUDA 13.0 |
| GPU | RTX 4060 Laptop, 8 GB |
| Training code | `a18dd83`; training behavior unchanged since |
| Training seeds | 42, 43, 44 |
| Training time | about 3.5 min for 300 iterations, about 18 min for 1,500 |
| Failed runs | No training run failed. One evaluation (E3) crashed and was repeated |
| Tests | 52 passing (`uv run pytest`) |

Checkpoints (`logs/`) and raw logs (`results/raw/`) are **only on the Ubuntu disk**, not on GitHub. The evaluation results are in `docs/data/`.
