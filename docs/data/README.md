# Raw results behind the figures

Per-condition evaluation results, copied from `results/raw/` (which Git ignores) so that every figure can be checked from a fresh clone.
All evaluations use `scripts/evaluate_checkpoints.py`: 1,024 robots, one episode each, deterministic policy, official observation noise on.
The commands below were reconstructed from the CSV contents (runs, latencies and seeds); the original shell history was not saved.

| File | Figure | Runs | Latency (steps of 20 ms) | Eval seeds |
|---|---|---|---|---|
| `latency_training_eval.csv` | `docs/figures/latency_training.png` | Methods A and B, seeds 42-44, `model_299.pt` | 0 1 2 4 8 | 1000 |
| `latency_eval_4096x24_s42.csv` | `docs/figures/latency.png` | parallelism-sweep policy 4096 x 24, seed 42 | 0 1 2 4 8 | 1000 1001 1002 |
| `latency_eval_512_2048_s42.csv` | `docs/figures/latency.png` | parallelism-sweep policies 512 x 192 and 2048 x 48, seed 42 | 0 1 2 4 8 | 1000 |
| `parallelism_sweep_eval.csv` | `docs/figures/parallelism_sweep.png` | all five sweep policies, seed 42 (4096 x 24 appears twice: one evaluation was repeated) | 0 | 1000 |
| `parallelism_sweep_runs.csv` | `docs/figures/parallelism_sweep.png` | wall time and peak VRAM per training run, seeds 42-44 | - | - |
| `parallelism_sweep_eval_s43_s44.csv` | `docs/figures/parallelism_sweep.png` | all five sweep policies, seeds 43 and 44 (E4) | 0 | 1000 |

Command behind `latency.png` (run from `~/IsaacLab`, then `python scripts/plot_latency.py`):

```bash
SWEEP=~/IsaacLab/logs/rsl_rl/unitree_go2_flat
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 1001 1002 \
    --out "$REPO/results/raw/latency/eval_4096x24_s42.csv" "$SWEEP"/*rudin_4096x24_s42
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 \
    --out "$REPO/results/raw/latency/eval_512_2048_s42.csv" "$SWEEP"/*rudin_512x192_s42 "$SWEEP"/*rudin_2048x48_s42
```

## Added on 2026-12-28

Each file is produced by a stage of `scripts/run_missing_experiments.sh`; the protocol is described with the results in `docs/EXPERIMENT_GAPS.md` and `docs/EXPERIMENT_PLAN.md`.

| File | Experiment | Stage or command |
|---|---|---|
| `e1_order_reversed.csv`, `e1_order_repeated.csv` | E1, evaluation order | commands in `EXPERIMENT_GAPS.md`, E1 |
| `e1_no_push.csv` | E1, pushes turned off | `e1b` |
| `e3_history_eval.csv` | E3, methods A, B, C1-C3 at 300 iterations | `e3`, then `e3eval` |
| `e3_directions_iter300.csv` | E3, velocity reached in 8 directions | `scripts/evaluate_directions.py` on the same runs plus `clean` |
| `e5_eval_official_noise.csv`, `e5_eval_no_noise.csv` | E5, noise-free baseline | `e5` |
| `mini_ppo_eval.csv` | E7 | `python -m mini_ppo.evaluate runs/{default,no_vclip,rewnorm,trunc_off}_s{1,2,3} --out ...` |
| `bt1_freeze_ab.csv.gz`, `bt1_freeze_ab_summary.csv` | BT1a/b, one row per robot, and summary | `bt1`, then `scripts/analyze_freeze.py` |
| `bt1_freeze_gait.csv.gz`, `bt1_freeze_gait_summary.csv`, `bt1_freeze_gait_decision.csv` | BT1c | `bt1c`, then `scripts/analyze_freeze.py` with the Method A rows of `bt1_freeze_ab` added |
| `bt1_gait_cost_latency.csv` | BT1c, gait variants at 0-40 ms | `evaluate_checkpoints.py --delay_steps 0 1 2 --seeds 1000` |
| `bt1_gait_cost_power.csv` | BT1c, power and torque | `evaluate_checkpoints.py --delay_steps 0 --seeds 1000 1001 1002` |
| `bt1_freeze_gait_1500.csv.gz`, `bt1_freeze_gait_1500_summary.csv`, `bt1_freeze_gait_1500_decision.csv` | BT1c at 1,500 iterations, Method A included | `bt1c_1500`, then `scripts/analyze_freeze.py` |
| `bt1_gait_cost_1500.csv` | BT1c at 1,500 iterations, power and torque at 0 and 40 ms | `bt1c_1500` |
| `e2_latency_1500.csv` | E2, A, B and C1 at 1,500 iterations, 0-160 ms | `e2` |
| `e6_noise_1500.csv`, `e6_dropout_1500.csv` | E6, A, B and C1 at 1,500 iterations | `e6` |
| `e6_noise_300.csv`, `e6_dropout_300.csv` | E6, A, B and C1-C3 at 300 iterations | `e6` |
| `e2_directions_iter1500.csv` | E2, velocity reached in 8 directions | `e2` |
| `bt1_freeze_1500.csv.gz`, `bt1_freeze_1500_summary.csv` | BT1a/b at 1,500 iterations: A, B and C1 | `bt1_1500`, then `scripts/analyze_freeze.py` |
| `e8_rough_eval.csv` | E8, A and B on rough terrain, seed 42, 0-160 ms; figure `docs/figures/rough_latency.png` | `e8`, then `plot_latency_training.py --csv results/raw/rough/eval.csv --name rough_latency --iterations 1500 --terrain "..."` |
| `e8_rough_training.csv` | E8, training curves: mean reward, terrain curriculum level and the velocity-tracking reward term per iteration | parsed from the RSL-RL console logs `logs/rough/*.log` (lines `Mean reward`, `Curriculum/terrain_levels`, `Episode_Reward/track_lin_vel_xy_exp`) |

Note: in `bt1_freeze_ab.csv.gz`, falls later than 5 s after the freeze are still marked as events, because the rollout ran on until the last robot's horizon.
`analyze_freeze.py` censors them at 5 s. Use the script or the summary, not the raw `event` column.
