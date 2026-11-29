#!/bin/bash
#SBATCH --job-name=s21-nyu-probe
#SBATCH --account=torch_pr_50_general
#SBATCH --partition=l40s,h100,h200,b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:44:00
#SBATCH --comment="preemption=yes;requeue=true"
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH --output=/scratch/yz11502/Research/stage2-s21-20261129/out/slurm-%j.log
set -euo pipefail
umask 077
run=/scratch/yz11502/Research/stage2-s21-20261129
bundle=$run/bundle_s21
out=$run/out
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/s21.${SLURM_JOB_ID:?}.XXXXXXXX")
export SLURM_TMPDIR="$work"
export S20_OUT="$out"
cd "$bundle"
sha256sum --strict -c SOURCE_BUNDLE.sha256
printf '%s  %s\n' d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27 /scratch/yz11502/Research/weights/lingbot-map-v2/model_weights.pt | sha256sum --strict -c -
mkdir -p "$work"/{tmp,ffi,pycache,cache,mpl,hf,torch,triton,cuda,flashinfer,home}
export TMPDIR="$work/tmp" LIBFFI_TMPDIR="$work/ffi" PYTHONPYCACHEPREFIX="$work/pycache"
export XDG_CACHE_HOME="$work/cache" HF_HOME="$work/hf" TORCH_HOME="$work/torch"
export TRITON_CACHE_DIR="$work/triton" CUDA_CACHE_PATH="$work/cuda" MPLCONFIGDIR="$work/mpl"
export FLASHINFER_WORKSPACE_BASE="$work/flashinfer" SINGULARITY_TMPDIR="$TMPDIR" SINGULARITY_CACHEDIR="$work/cache"
export PYTHONNOUSERSITE=1 PYTHONPATH="$bundle" HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
for var in SLURM_TMPDIR SLURM_JOB_ID SLURM_JOB_PARTITION TMPDIR LIBFFI_TMPDIR PYTHONPYCACHEPREFIX XDG_CACHE_HOME HF_HOME TORCH_HOME TRITON_CACHE_DIR CUDA_CACHE_PATH MPLCONFIGDIR FLASHINFER_WORKSPACE_BASE PYTHONNOUSERSITE PYTHONPATH HF_HUB_OFFLINE OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS S20_OUT CUDA_VISIBLE_DEVICES PYTEST_DISABLE_PLUGIN_AUTOLOAD; do
    [[ -z ${!var:-} ]] || export "SINGULARITYENV_${var}=${!var}"
done
date -u
hostname
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total --format=csv -l 60 >> "$out/gpu-monitor.csv" &
monitor=$!
finish() {
    kill "$monitor" 2>/dev/null || true
    wait "$monitor" 2>/dev/null || true
    rm -rf -- "$work"
}
trap finish EXIT
stop() {
    touch "$work/stop"
    if [[ -s "$work/worker.pid" ]]; then
        read -r worker < "$work/worker.pid"
        [[ $worker =~ ^[0-9]+$ ]] && kill -TERM "$worker" 2>/dev/null || true
    fi
}
trap stop TERM
singularity exec --cleanenv --nv --home "$work/home" -B /scratch/lg154 -B /scratch/yz11502 -B "$work:$work" --pwd "$bundle" \
    /share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif \
    bash -c 'echo "$$" > "$SLURM_TMPDIR/worker.pid"; [[ ! -f "$SLURM_TMPDIR/stop" ]] || exit 75; exec "$@"' _ \
    /scratch/lg154/conda-envs/memnav/bin/python -u -m token_field.stage2_memory.s21 &
child=$!
rc=0
wait "$child" || rc=$?
if [[ -f "$work/stop" ]]; then
    while kill -0 "$child" 2>/dev/null; do wait "$child" || true; done
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
(( rc == 0 )) || exit "$rc"
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
trap 'rm -rf -- "$work"' EXIT
cd "$out"
# Slurm may still append to its own log. Only hash closed result files here.
find . -maxdepth 1 -type f ! -name 'slurm-*.log' ! -name 'outputs.sha256*' -printf '%P\0' | LC_ALL=C sort -z | xargs -0 sha256sum > outputs.sha256.tmp
mv outputs.sha256.tmp outputs.sha256
sha256sum --strict --quiet -c outputs.sha256
date -u
