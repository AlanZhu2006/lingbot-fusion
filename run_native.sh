#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exp=${EXPERIMENT_DIR:-runs/pilot}
python_bin=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
for arm in lidar flow teacher; do
    if [[ -f "$exp/fit-native-$arm/results.json" ]]; then continue; fi
    if [[ "$arm" == teacher ]]; then required=teacher; else required=lidar; fi
    for ((checks=0;checks<720;checks++)); do
        [[ -s "$exp/fit-$required/results.json" ]] && break
        sleep 10
    done
    test -s "$exp/fit-$required/results.json"
    (
        flock -x 9
        nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader
        systemd-run --user --scope --quiet -p MemoryMax=22G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$python_bin" -u native_ttt.py "$exp" "$exp/fit-native-$arm" --vision "$arm"
    ) 9>.gpu.lock > "$exp/native-$arm.log" 2>&1
done
"$python_bin" summarize.py "$exp" "$exp/native-report.json"
