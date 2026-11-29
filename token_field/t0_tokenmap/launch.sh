#!/bin/bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export XFORMERS_DISABLED=1 ABOT_RECON_NO_TQDM=1 HF_HUB_OFFLINE=1
out="$PWD/runs/t0-tokenmap-20261129"
export XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache/cuda" MPLCONFIGDIR="$out/cache/mpl"
export TRITON_CACHE_DIR="$out/cache/triton" TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor"
envname=lingbot-map
if [[ "$1" == extract ]]; then
    envname=memnav
fi
module="$1"
shift
exec "/home/asus/miniconda3/envs/$envname/bin/python" -Bu -m "token_field.t0_tokenmap.$module" "$@"
