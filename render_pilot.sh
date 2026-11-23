#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
pilot=${EXPERIMENT_DIR:-runs/pilot}
habitat_py=${HABITAT_PY:-/home/asus/miniconda3/envs/habitat/bin/python}
python_bin=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
mkdir -p "$pilot"
scope=(systemd-run --user --scope --quiet -p MemoryMax=12G -p MemorySwapMax=0 --)
(
    flock -x 9
    "${scope[@]}" env OMP_NUM_THREADS=2 HABITAT_SIM_LOG=quiet MAGNUM_LOG=quiet "$habitat_py" -u render_episodes.py \
        --mp3d "${MP3D_ROOT:-/home/asus/Research/datasets/mp3d}" \
        --hm3d-val "${HM3D_VAL:-/data/research/pengyue/light-tic-oracle-4090/runtime/data/scene_datasets/hm3d/val}" \
        --hm3d-fallback "${HM3D_FALLBACK:-/data/research/pengyue/light-tic-oracle-4090/mini}" \
        --output "$pilot/events"
) 9>.gpu.lock
"${scope[@]}" env OMP_NUM_THREADS=2 "$python_bin" audit_data.py "$pilot/events" "$pilot/data-audit.json"
"${scope[@]}" env OMP_NUM_THREADS=2 PYTHONPATH="$PWD/.protobuf5:$PWD/.deps" "$python_bin" -u pin_anchors.py "$pilot/events" "$pilot/pin"
"${scope[@]}" env OMP_NUM_THREADS=2 "$python_bin" -u visual_proposals.py "$pilot/events" "$pilot/flow"

