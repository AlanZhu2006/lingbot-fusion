#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pilot=${EXPERIMENT_DIR:-runs/pilot}
alt=${ESTIMATED_DIR:-runs/estimated}
python_bin=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
mkdir -p "$alt"
for ((i=0;i<720;i++)); do
    [[ -s "$pilot/fit-flow/results.json" ]] && break
    sleep 10
done
test -s "$pilot/fit-flow/results.json"
run() {
    systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$python_bin" -u "$@"
}
run estimate_poses.py "$pilot" "$alt" > "$alt/poses.log" 2>&1
PYTHONPATH="$PWD/.protobuf5:$PWD/.deps" run pin_anchors.py "$alt/events" "$alt/pin" > "$alt/pin.log" 2>&1
run visual_proposals.py "$alt/events" "$alt/flow" > "$alt/flow.log" 2>&1
run prepare.py "$alt" "$alt/prepared_native" > "$alt/prepare.log" 2>&1
run transfer.py "$pilot" "$alt" > "$alt/transfer.log" 2>&1
