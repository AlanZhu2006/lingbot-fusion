#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
runtime=/home/asus/miniconda3/envs/lingbot-map
path="$PWD/runs/long-oxford/pydeps:$PWD/.protobuf5:$PWD/.deps:$PWD"
arm=${1:?specify arm}
seed=${2:-42}
root="${3:-runs/late-loop/pin-input}"
mkdir -p "$root"
[[ -e "$root/fast" ]] || ln -s "$PWD/runs/long-oxford/fast" "$root/fast"
# Run the host Git binary with its own glibc, solely for the upstream run receipt.
threads=4
cores=4
cpu_set=0,2,4,6
extra=()
if [[ ${4:-} == common ]]; then
  threads=1
  cores=6
  cpu_set=0,2,4,6,8,10
  extra=(--branch-at-loop)
fi
docker run -v /lib/x86_64-linux-gnu:/host-lib:ro -v /usr/bin/git:/host-git:ro -v "$PWD/late_loop/host-git.sh:/usr/local/bin/git:ro" --rm --user "$(id -u):$(id -g)" --memory=22g --memory-swap=22g --cpus="$cores" --cpuset-cpus="${PIN_CPUS:-$cpu_set}" \
  -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -e TVM_FFI_DISABLE_TORCH_C_DLPACK=1 -e PYTHONPATH="$path" \
  -e PYTHONHASHSEED=42 -e OMP_NUM_THREADS="$threads" -e MKL_NUM_THREADS="$threads" -e OPENBLAS_NUM_THREADS=1 \
  -v "$runtime:$runtime:ro" -v "$PWD:$PWD" -w "$PWD" ros:noetic-perception \
  "$runtime/bin/python" -u long_sequence/pin_front.py "$root" --feedback "$arm" --seed "$seed" "${extra[@]}"
