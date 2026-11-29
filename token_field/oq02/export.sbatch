#!/bin/bash
#SBATCH --job-name=oq02-lingbot
#SBATCH --account=torch_pr_50_general
#SBATCH --partition=l40s,h100,h200,b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --comment="preemption=yes;requeue=true"
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH --output=oq02-lingbot-%j.log
set -euo pipefail
umask 077

run=$(realpath "${SLURM_SUBMIT_DIR:?}")
bundle=$run/bundle
weights_dir=/scratch/yz11502/Research/weights/lingbot-map-v2
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python

work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/s0lb2.${SLURM_JOB_ID:?}.XXXXXXXX")
export SLURM_TMPDIR="$work"
out="$run/out"
monitor=
stopping=0

cleanup() {
    if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi
    rm -rf -- "$work"
}
stop() {
    stopping=1
    touch "$work/stop"
    if [[ -s "$work/worker.pid" ]]; then
        read -r worker < "$work/worker.pid"
        if [[ $worker =~ ^[0-9]+$ ]]; then kill -TERM "$worker" 2>/dev/null || true; fi
    fi
}
boundary() {
    if (( stopping )); then
        scontrol requeue "$SLURM_JOB_ID"
        exit 0
    fi
}
trap cleanup EXIT
trap stop TERM

mkdir -p "$out" "$work"/{src,tmp,ffi,pycache,cache,mpl,triton,cuda,flashinfer,home}

# Strict SHA-256 verification before launching Python
(cd "$bundle" && sha256sum --strict -c SOURCE_BUNDLE.sha256)
printf '%s  %s\n' d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27 "$weights_dir/model_weights.pt" | sha256sum --strict -c -

tar -xf "$bundle/stage0_source.tar" -C "$work/src"
cp "$bundle/export.py" "$work/src/export.py"

export SINGULARITY_TMPDIR="$work/tmp" SINGULARITY_CACHEDIR="$work/cache"
export TMPDIR="$work/tmp" LIBFFI_TMPDIR="$work/ffi" PYTHONPYCACHEPREFIX="$work/pycache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HOME="$work/cache/hf" MPLCONFIGDIR="$work/mpl"
export XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/cache/torch" CUDA_CACHE_PATH="$work/cuda"
export TRITON_CACHE_DIR="$work/triton" FLASHINFER_WORKSPACE_BASE="$work/flashinfer"
export PYTHONNOUSERSITE=1 PYTHONPATH="$work/src"

for var in SLURM_TMPDIR TMPDIR LIBFFI_TMPDIR PYTHONPYCACHEPREFIX OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS HF_HUB_OFFLINE HF_HOME MPLCONFIGDIR XDG_CACHE_HOME TORCH_HOME CUDA_CACHE_PATH TRITON_CACHE_DIR FLASHINFER_WORKSPACE_BASE PYTHONNOUSERSITE PYTHONPATH; do
    export "SINGULARITYENV_${var}=${!var}"
done
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi

container=(singularity exec --cleanenv --nv --home "$work/home" -B /scratch/lg154 -B /scratch/yz11502 -B "$work:$work" --pwd "$work/src" "$image")

nvidia-smi --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 60 >> "$out/gpu-monitor.csv" &
monitor=$!

boundary
"${container[@]}" bash -c '
    echo "$$" > "$SLURM_TMPDIR/worker.pid"
    [[ ! -e "$SLURM_TMPDIR/stop" ]] || exit 75
    exec "$@"
' _ "$py" -u "$work/src/export.py" "$bundle/oq02_cam0.tar" "$out" "$weights_dir" &
child=$!
rc=0
wait "$child" || rc=$?
if (( stopping )); then
    while kill -0 "$child" 2>/dev/null; do wait "$child" || true; done
fi
rm -f "$work/worker.pid"
boundary
if (( rc != 0 )); then exit "$rc"; fi

kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
monitor=

cd "$out"
sha256sum oq02_A1.npz oq02_A8.npz > export.sha256.tmp
sync -f export.sha256.tmp
mv export.sha256.tmp export.sha256
sha256sum --strict -c export.sha256
boundary
