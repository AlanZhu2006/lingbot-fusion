#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 XFORMERS_DISABLED=1 HF_HUB_OFFLINE=1 ABOT_RECON_NO_TQDM=1
out="$PWD/runs/t1-tokenreadout-20261129"
export XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache/cuda" MPLCONFIGDIR="$out/cache/mpl"
export TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor" TRITON_CACHE_DIR="$out/cache/triton"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
envname=lingbot-map
if [[ "$1" == extract || "$1" == train ]]; then envname=memnav; fi
module="$1"
shift
exec taskset -c 0-9 "/home/asus/miniconda3/envs/$envname/bin/python" -Bu -m "token_field.t1_tokenreadout.$module" "$@"
