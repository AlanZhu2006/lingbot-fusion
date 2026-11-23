#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pilot=${EXPERIMENT_DIR:-runs/pilot}
alt=${ESTIMATED_DIR:-runs/estimated}
py=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
wait_file() {
    for ((i=0;i<720;i++)); do [[ -s "$1" ]] && return; sleep 10; done
    test -s "$1"
}
wait_file "$alt/report.json"
for arm in lidar flow teacher; do
    wait_file "$pilot/fit-native-$arm/results.json"
    if [[ "$arm" == teacher ]]; then
        wait_file "$pilot/fit-teacher/results.json"
        scope=(systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2)
        "${scope[@]}" "$py" -u visual_proposals.py "$alt/events" "$alt/teacher" --matches "$pilot/teacher" >"$alt/teacher.log" 2>&1
        "${scope[@]}" "$py" -u prepare.py "$alt" "$alt/prepared" --teacher >"$alt/prepare-teacher.log" 2>&1
        "${scope[@]}" "$py" transfer.py "$pilot" "$alt" --teacher >>"$alt/transfer.log" 2>&1
    fi
    if [[ ! -s "$alt/fit-native-$arm/results.json" ]]; then
        flock -x .gpu.lock systemd-run --user --scope --quiet -p MemoryMax=22G -p MemorySwapMax=0 -- \
            env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -u transfer_native.py "$pilot" "$alt" "$arm" >"$alt/native-$arm.log" 2>&1
    fi
done
