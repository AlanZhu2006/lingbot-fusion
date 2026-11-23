#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
root=${OXFORD_DIR:-runs/oxford}
pilot=${EXPERIMENT_DIR:-runs/pilot}
mkdir -p "$root"
run() {
    systemd-run --user --scope --quiet -p MemoryMax=24G -p MemorySwapMax=0 -- env OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -u "$@"
}
gpu() { ( flock -x 9; run "$@"; ) 9>.gpu.lock; }
wait_for() { for ((i=0;i<720;i++)); do [[ -s "$1" ]] && return; sleep 10; done; test -s "$1"; }
run oxford_events.py "$root" >"$root/collect.log" 2>&1
PYTHONPATH="$PWD/.protobuf5:$PWD/.deps" run pin_anchors.py "$root/events" "$root/pin" >"$root/pin.log" 2>&1
run visual_proposals.py "$root/events" "$root/flow" >"$root/flow.log" 2>&1
wait_for weights/lingbot-map.pt
gpu encode.py "$root/events" "$root/features" >"$root/encode.log" 2>&1
wait_for weights/V1.1.pth
gpu visual_proposals.py "$root/events" "$root/teacher" --teacher >"$root/teacher.log" 2>&1
run prepare.py "$root" "$root/prepared_full" --teacher --stride 1 >"$root/prepare.log" 2>&1
wait_for "$pilot/fit-native-teacher/results.json"
gpu oxford_score.py "$pilot" "$root" >"$root/score.log" 2>&1
