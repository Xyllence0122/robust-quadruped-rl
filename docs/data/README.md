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
| `parallelism_sweep_runs.csv` | `docs/figures/parallelism_sweep.png` | wall time and peak VRAM per training run | - | - |

Command behind `latency.png` (run from `~/IsaacLab`, then `python scripts/plot_latency.py`):

```bash
SWEEP=~/IsaacLab/logs/rsl_rl/unitree_go2_flat
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 1001 1002 \
    --out "$REPO/results/raw/latency/eval_4096x24_s42.csv" "$SWEEP"/*rudin_4096x24_s42
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 \
    --out "$REPO/results/raw/latency/eval_512_2048_s42.csv" "$SWEEP"/*rudin_512x192_s42 "$SWEEP"/*rudin_2048x48_s42
```

Newer experiments (E1-E8, BT1) save their CSV files next to this file under the experiment name.
