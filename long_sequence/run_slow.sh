#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=runs/long-oxford
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
export PYTHONPATH="$PWD/$root/pydeps:$PWD/.protobuf5:$PWD/.deps:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cpu() { systemd-run --user --scope --quiet -p MemoryMax=16G -p MemorySwapMax=0 -- env PYTHONPATH="$PYTHONPATH" OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$py" -u "$@"; }
gpu() { (flock -x 9; nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader; cpu "$@") 9>.gpu.lock; }
case "$1" in
 pin) cpu long_sequence/events.py "$root"; touch "$root/retrieval.done"; gpu long_sequence/pin_front.py "$root" ;;
 feedback) gpu long_sequence/pin_front.py "$root" --feedback "$2" --variant "$3" --seed "${4:-42}" ;;
 rate10) if [[ "$2" = uniform ]]; then gpu long_sequence/pin_front.py "$root/rate10" --uniform; else gpu long_sequence/pin_front.py "$root/rate10"; fi ;;
 uniform) gpu long_sequence/pin_front.py "$root" --uniform ;;
 visual)
    while [[ ! -f "$root/retrieval.done" ]]; do sleep 2; done
    cpu long_sequence/sparse.py "$root"
    gpu encode.py "$root/events" "$root/features"
    for ((n=0;n<600;n++)); do [[ -s "$root/pin-fast/trajectory.npz" ]] && break; sleep 2; done
    test -s "$root/pin-fast/trajectory.npz"
    for v in full sparse; do gpu long_sequence/visual.py "$root" --variant "$v"; done ;;
 graph) for v in full sparse; do cpu long_sequence/graphs.py "$root" --variant "$v"; done ;;
esac
