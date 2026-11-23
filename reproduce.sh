#!/usr/bin/env bash
# Reproduce the workstation pilot, numerical controls and compact reports from this checkout.
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
pilot=${EXPERIMENT_DIR:-runs/pilot}
estimated=${ESTIMATED_DIR:-runs/estimated}
oxford=${OXFORD_DIR:-runs/oxford}
extra="$(dirname "$pilot")/partial-pooling"
report_dir=${REPORT_DIR:-reports}
cpu=(systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2)
bash bootstrap_sources.sh
bash render_pilot.sh
python3 -u fetch_weights.py
bash run_pilot.sh
bash run_native.sh
bash run_estimated.sh
bash run_transfer_native.sh
bash run_oxford.sh
"${cpu[@]}" "$py" audit_no_leak.py "$pilot" "$pilot/leakage.json"
"${cpu[@]}" "$py" check_solver.py "$pilot/solver-check.json"
"${cpu[@]}" "$py" loop_retrieval.py "$pilot" "$pilot/loop-report.json"
"${cpu[@]}" "$py" oxford_calibration.py "$oxford"
mkdir -p "$extra"
for arm in global-scale hierarchical; do
    if [[ ! -s "$extra/fit-$arm/results.json" ]]; then
        "${cpu[@]}" "$py" train.py "$pilot/prepared_native" "$extra/fit-$arm" --fit "$arm"
    fi
done
"${cpu[@]}" "$py" exploratory.py "$extra" "$pilot" "$estimated" "$oxford"
flock -x .gpu.lock systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 "$py" latency.py "$pilot"
"${cpu[@]}" "$py" report.py "$pilot" "$estimated" "$report_dir" --oxford "$oxford" --exploratory "$extra"
"${cpu[@]}" "$py" plot_results.py "$report_dir"
