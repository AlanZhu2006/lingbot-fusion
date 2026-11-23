#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root=runs/long-oxford
out="${1:-runs/late-loop}"
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
export PYTHONPATH="$PWD/$root/pydeps:$PWD/.protobuf5:$PWD/.deps:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"$py" late_loop/stage_edges.py "$out"
for sigma in 1 0.5 2; do
  "$py" long_sequence/graphs.py "$root" --dense-pin --visual-root "$out/pin-input" --arms pin_graph frozen head shared8 token --sigma-mult "$sigma" --output "$out/pin-sigma-$sigma.npz"
done
"$py" long_sequence/graphs.py "$root" --dense-pin --backbone lio --no-pin-loops --visual-root "$out/pin-input" --arms pin_graph frozen head shared8 token --output "$out/lio.npz"
