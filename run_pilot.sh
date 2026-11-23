#!/usr/bin/env bash
# Run from this checkout on the workstation. Each completed stage can be reused.
set -euo pipefail
cd "$(dirname "$0")"
exp=${EXPERIMENT_DIR:-runs/pilot}
python_bin=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
mkdir -p "$exp"
run_cpu() {
    systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$python_bin" -u "$@"
}
run_gpu() {
    (
        flock -x 9
        nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
        systemd-run --user --scope --quiet -p MemoryMax=24G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$python_bin" -u "$@"
    ) 9>.gpu.lock
}
await_weight() {
    local t=0
    while [[ ! -s "weights/$1" ]]; do
        if (( t >= 7200 )); then echo "Waiting for verified $1 timed out" >&2; return 1; fi
        sleep 10
        t=$((t+10))
    done
}
train_arm() {
    local data=$1 arm=$2 out="$exp/fit-$2"
    [[ -f "$out/results.json" ]] && return
    run_cpu train.py "$data" "$out" --fit "$arm" > "$exp/train-$arm.log" 2>&1
}
await_weight lingbot-map.pt
run_gpu encode.py "$exp/events" "$exp/features" > "$exp/lingbot.log" 2>&1
run_cpu prepare.py "$exp" "$exp/prepared_native" > "$exp/prepare-native.log" 2>&1
for arm in scalar shared lidar flow; do train_arm "$exp/prepared_native" "$arm"; done
await_weight V1.1.pth
run_gpu visual_proposals.py "$exp/events" "$exp/teacher" --teacher > "$exp/teacher.log" 2>&1
run_cpu prepare.py "$exp" "$exp/prepared" --teacher > "$exp/prepare-teacher.log" 2>&1
train_arm "$exp/prepared" teacher
run_cpu summarize.py "$exp" "$exp/report.json"

