#!/usr/bin/env bash
# Train Method A (no latency) and Method B (random latency) on several seeds, then evaluate all of them.
#
# Usage: scripts/run_latency_training.sh [seed ...]
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
OUT="$REPO/results/raw/latency_training"
SEEDS=("$@")
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(42 43 44)

mkdir -p "$OUT"
cd "$ISAACLAB_DIR"
runs=()
for seed in "${SEEDS[@]}"; do
    for method in baseline randomized_latency; do
        name="${method}_s${seed}"
        echo "$(date +%H:%M:%S) train $name"
        uv run --no-sync python "$REPO/scripts/train.py" --config "$REPO/configs/$method.yaml" --seed "$seed" \
            > "$OUT/$name.log" 2>&1
        grep "Training time" "$OUT/$name.log"
        runs+=("$REPO/logs/latency/$name")
    done
done
echo "$(date +%H:%M:%S) evaluate"
uv run --no-sync python "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 \
    --out "$OUT/eval.csv" "${runs[@]}" > "$OUT/eval.log" 2>&1
echo "$(date +%H:%M:%S) done"
