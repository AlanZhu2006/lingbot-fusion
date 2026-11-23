#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
runtime=/home/asus/miniconda3/envs/lingbot-map
camera_mount=()
runtime_env=()
if [[ ${1:-} == history_write/window.py ]]; then
  camera_mount=(-v /home/asus/datasets/oxford_spires/observatory_quarter_01/images/cam0:/oxford-cam0:ro)
elif [[ ${1:-} == late_loop/retrieve.py || ${1:-} == token_surface/*.py ]]; then
  camera_mount=(-v /home/asus/datasets/oxford_spires:/home/asus/datasets/oxford_spires:ro)
fi
if [[ ${1:-} == token_surface/loop_backend.py || ${1:-} == token_surface/revisit.py ]]; then
  runtime_env=(-e "PYTHONPATH=$PWD/runs/long-oxford/pydeps:$PWD/.protobuf5:$PWD/.deps:$PWD")
fi
docker run "${camera_mount[@]}" "${runtime_env[@]}" --rm --memory="${HISTORY_MEMORY:-22g}" --memory-swap="${HISTORY_MEMORY:-22g}" --cpus=8 --cpuset-cpus="${HISTORY_CPUS:-0,2,4,6,8,10,12,14}" --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -e TVM_FFI_DISABLE_TORCH_C_DLPACK=1 \
  -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=1 \
  -v "$runtime:$runtime:ro" -v "$PWD:$PWD" -w "$PWD" ros:noetic-perception "$runtime/bin/python" -u "$@"
