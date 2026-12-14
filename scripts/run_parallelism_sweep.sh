#!/usr/bin/env bash
# Scaled-down study of Rudin et al. 2021 (arXiv:2109.11978), Sec. 4.1:
# keep the PPO batch fixed (num_envs * num_steps = 98304) and vary the number of parallel robots.
#
# Usage: scripts/run_parallelism_sweep.sh [seed] [num_envs ...]
set -uo pipefail

ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
OUT="$(cd "$(dirname "$0")/.." && pwd)/results/raw/parallelism_sweep"
TASK=Isaac-Velocity-Flat-UnitreeGo2
BATCH=98304
ITERATIONS=300

SEED="${1:-42}"
shift || true
ENVS=("$@")
[ ${#ENVS[@]} -eq 0 ] && ENVS=(8192 16384 2048 512)

mkdir -p "$OUT"
[ -f "$OUT/runs.csv" ] || echo "run_name,num_envs,num_steps,seed,exit_code,wall_s,peak_vram_mib" > "$OUT/runs.csv"
cd "$ISAACLAB_DIR" || exit 1

for n in "${ENVS[@]}"; do
    if (( BATCH % n != 0 )); then echo "skip $n: does not divide $BATCH"; continue; fi
    steps=$(( BATCH / n ))
    name="rudin_${n}x${steps}_s${SEED}"
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$OUT/$name.vram" &
    monitor=$!
    start=$(date +%s)
    uv run --no-sync isaaclab train --rl_library rsl_rl --task "$TASK" \
        --num_envs "$n" --max_iterations "$ITERATIONS" --seed "$SEED" --run_name "$name" \
        "agent.num_steps_per_env=$steps" > "$OUT/$name.log" 2>&1
    rc=$?
    wall=$(( $(date +%s) - start ))
    kill "$monitor"; wait "$monitor" 2>/dev/null
    echo "$name,$n,$steps,$SEED,$rc,$wall,$(sort -n "$OUT/$name.vram" | tail -1)" | tee -a "$OUT/runs.csv"
done
