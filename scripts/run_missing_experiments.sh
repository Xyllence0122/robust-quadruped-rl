#!/usr/bin/env bash
# Queue for the missing experiments (docs/EXPERIMENT_GAPS.md, docs/EXPERIMENT_PLAN.md). One GPU job at a time.
#
# Usage: scripts/run_missing_experiments.sh STAGE [STAGE ...]   (stages: smoke bt1 e5 e3 e3eval bt1c e1b e2 e6 bt1_1500 bt1c_1500 e4 e8)
set -uo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
ISAACLAB_DIR="${ISAACLAB_DIR:-$HOME/IsaacLab}"
RAW="$REPO/results/raw"
SEEDS=(42 43 44)
cd "$ISAACLAB_DIR" || exit 1
py() { uv run --no-sync python "$@"; }

# train CONFIG SEED LOG_ROOT [extra args]: skips runs that already have a final checkpoint.
train() {
    local config=$1 seed=$2 root=$3; shift 3
    local name
    name="$(basename "$config" .yaml)_s$seed"
    if ls "$root/$name"/model_*.pt >/dev/null 2>&1 && grep -q "Training time" "$root/$name.log" 2>/dev/null; then
        echo "$(date +%H:%M:%S) skip $name (done)"; return
    fi
    rm -rf "${root:?}/$name"
    mkdir -p "$root"
    echo "$(date +%H:%M:%S) train $name"
    py "$REPO/scripts/train.py" --config "$REPO/configs/$config.yaml" --seed "$seed" --log_root "$root" "$@" \
        > "$root/$name.log" 2>&1 || echo "FAILED $name (exit $?)"
    grep "Training time" "$root/$name.log"
}

for stage in "$@"; do
    echo "=== $(date +%H:%M:%S) stage $stage"
    case $stage in
    smoke)
        root=/tmp/rqrl_smoke; rm -rf $root
        train baseline 1 $root --max_iterations 2
        train history_both 1 $root --max_iterations 2
        ;;
    bt1)
        py "$REPO/scripts/evaluate_freeze.py" --out "$RAW/bt1/freeze_ab.csv" \
            "$REPO"/logs/latency/baseline_s4? "$REPO"/logs/latency/randomized_latency_s4? > "$RAW/bt1/freeze_ab.log" 2>&1
        ;;
    e5)
        for s in "${SEEDS[@]}"; do train clean "$s" "$REPO/logs/latency"; done
        runs=("$REPO"/logs/latency/clean_s4? "$REPO"/logs/latency/baseline_s4?)
        py "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 --seeds 1000 1001 1002 \
            --out "$RAW/clean/eval_official_noise.csv" "${runs[@]}" > "$RAW/clean/eval_official_noise.log" 2>&1
        py "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 --seeds 1000 1001 1002 --no_obs_noise \
            --out "$RAW/clean/eval_no_noise.csv" "${runs[@]}" > "$RAW/clean/eval_no_noise.log" 2>&1
        ;;
    e3)
        for c in history_actions history_obs history_both; do
            for s in "${SEEDS[@]}"; do train $c "$s" "$REPO/logs/latency"; done
        done
        py "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 1001 1002 \
            --out "$RAW/history/eval.csv" "$REPO"/logs/latency/{baseline,randomized_latency,history_actions,history_obs,history_both}_s4? \
            > "$RAW/history/eval.log" 2>&1
        ;;
    bt1c)
        for c in gait_low gait_long_steps gait_short_steps; do
            for s in "${SEEDS[@]}"; do train $c "$s" "$REPO/logs/gait"; done
        done
        py "$REPO/scripts/evaluate_freeze.py" --out "$RAW/bt1/freeze_gait.csv" \
            "$REPO"/logs/gait/gait_*_s4? > "$RAW/bt1/freeze_gait.log" 2>&1
        ;;
    e3eval)
        py "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 2 4 8 --seeds 1000 1001 1002 \
            --out "$RAW/history/eval.csv" "$REPO"/logs/latency/{baseline,randomized_latency,history_actions,history_obs,history_both}_s4? \
            > "$RAW/history/eval.log" 2>&1
        ;;
    e1b)
        mkdir -p "$RAW/order"
        py "$REPO/scripts/evaluate_checkpoints.py" --delay_steps 0 1 --seeds 1000 1001 1002 --no_push \
            --out "$RAW/order/no_push.csv" "$REPO"/logs/latency/baseline_s4? > "$RAW/order/no_push.log" 2>&1
        ;;
    e6)
        mkdir -p "$RAW/sensor"
        short=("$REPO"/logs/latency/{baseline,randomized_latency,history_actions,history_obs,history_both}_s4?)
        long=("$REPO"/logs/latency_1500/*_s4?)
        py "$REPO/scripts/evaluate_checkpoints.py" --noise_scales 0 1 2 4 8 \
            --out "$RAW/sensor/noise_300.csv" "${short[@]}" > "$RAW/sensor/noise_300.log" 2>&1
        py "$REPO/scripts/evaluate_checkpoints.py" --dropouts 0.25 0.5 0.75 0.9 \
            --out "$RAW/sensor/dropout_300.csv" "${short[@]}" > "$RAW/sensor/dropout_300.log" 2>&1
        py "$REPO/scripts/evaluate_checkpoints.py" --checkpoint model_1499.pt --noise_scales 0 1 2 4 8 \
            --out "$RAW/sensor/noise_1500.csv" "${long[@]}" > "$RAW/sensor/noise_1500.log" 2>&1
        py "$REPO/scripts/evaluate_checkpoints.py" --checkpoint model_1499.pt --dropouts 0.25 0.5 0.75 0.9 \
            --out "$RAW/sensor/dropout_1500.csv" "${long[@]}" > "$RAW/sensor/dropout_1500.log" 2>&1
        ;;
    bt1c_1500)
        for c in gait_low gait_long_steps gait_short_steps; do
            for s in "${SEEDS[@]}"; do train $c "$s" "$REPO/logs/gait_1500" --max_iterations 1500; done
        done
        py "$REPO/scripts/evaluate_freeze.py" --checkpoint model_1499.pt --out "$RAW/bt1/freeze_gait_1500.csv" \
            "$REPO"/logs/gait_1500/gait_*_s4? "$REPO"/logs/latency_1500/baseline_s4? > "$RAW/bt1/freeze_gait_1500.log" 2>&1
        py "$REPO/scripts/evaluate_checkpoints.py" --checkpoint model_1499.pt --delay_steps 0 2 --seeds 1000 1001 1002 \
            --out "$RAW/bt1/gait_cost_1500.csv" "$REPO"/logs/gait_1500/gait_*_s4? "$REPO"/logs/latency_1500/baseline_s4? \
            > "$RAW/bt1/gait_cost_1500.log" 2>&1
        ;;
    bt1_1500)
        py "$REPO/scripts/evaluate_freeze.py" --checkpoint model_1499.pt --out "$RAW/bt1/freeze_1500.csv" \
            "$REPO"/logs/latency_1500/*_s4? > "$RAW/bt1/freeze_1500.log" 2>&1
        ;;
    e2)
        for s in "${SEEDS[@]}"; do for m in baseline randomized_latency history_actions; do
            train $m "$s" "$REPO/logs/latency_1500" --max_iterations 1500
        done; done
        py "$REPO/scripts/evaluate_checkpoints.py" --checkpoint model_1499.pt --delay_steps 0 1 2 4 8 \
            --seeds 1000 1001 1002 --out "$RAW/latency_1500/eval.csv" "$REPO"/logs/latency_1500/*_s4? \
            > "$RAW/latency_1500/eval.log" 2>&1
        mkdir -p "$RAW/directions"
        py "$REPO/scripts/evaluate_directions.py" --checkpoint model_1499.pt --out "$RAW/directions/iter1500.csv" \
            "$REPO"/logs/latency_1500/*_s4? > "$RAW/directions/iter1500.log" 2>&1
        ;;
    e4)
        for s in 43 44; do "$REPO/scripts/run_parallelism_sweep.sh" $s 4096 2048 512 8192 16384; done
        runs=$(ls -d "$ISAACLAB_DIR"/logs/rsl_rl/unitree_go2_flat/*rudin_*_s4[34])
        py "$REPO/scripts/evaluate_checkpoints.py" --out "$RAW/parallelism_sweep/eval_s43_s44.csv" $runs \
            > "$RAW/parallelism_sweep/eval_s43_s44.log" 2>&1
        ;;
    e8)
        for m in rough_baseline rough_randomized_latency; do train $m 42 "$REPO/logs/rough"; done
        py "$REPO/scripts/evaluate_checkpoints.py" --task Isaac-Velocity-Rough-UnitreeGo2 --checkpoint model_1499.pt \
            --delay_steps 0 1 2 4 8 --seeds 1000 --out "$RAW/rough/eval.csv" "$REPO"/logs/rough/*_s4? \
            > "$RAW/rough/eval.log" 2>&1
        ;;
    *) echo "unknown stage $stage"; exit 1 ;;
    esac
done
echo "=== $(date +%H:%M:%S) all done"
