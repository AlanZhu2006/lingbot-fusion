#!/bin/bash
#SBATCH --job-name=tf_gate1b0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=l40s
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:40:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
set -euo pipefail
[[ $(id -un) == yz11502 ]]
umask 077
root=${GATE1B0_ROOT:-${SLURM_SUBMIT_DIR:?}}
cd "$root"
[[ $(sha256sum uploads.sha256 | cut -d' ' -f1) == "${UPLOAD_SHA256:?}" ]]
sha256sum --strict -c uploads.sha256
for name in gate1b0_source.tar oq01_gate1b0_data.tar dinov2_vitb14_pretrain.pth; do
    grep -Fq "  $name" uploads.sha256
done
if [[ -d results ]]; then
    (cd results && sha256sum --strict -c results.sha256)
    exit 0
fi
export SLURM_TMPDIR=${SLURM_TMPDIR:-$(mktemp -d "/tmp/gate1b0.${SLURM_JOB_ID}.XXXXXXXX")}
work=$(mktemp -d "$SLURM_TMPDIR/gate1b0.XXXXXXXX")
bundle="$work/bundle"
mkdir -p "$bundle" "$work"/{out,tmp,ffi,cache,hf,torch,cuda,triton,mpl,home,pycache,singularity}
tar -xf gate1b0_source.tar -C "$bundle"
[[ $(sha256sum "$bundle/SOURCE_BUNDLE.sha256" | cut -d' ' -f1) == "${SOURCE_SHA256:?}" ]]
(cd "$bundle" && sha256sum --strict -c SOURCE_BUNDLE.sha256)
chmod -R a-w "$bundle"
export TMPDIR="$work/tmp" SINGULARITY_TMPDIR="$work/tmp" SINGULARITY_CACHEDIR="$work/singularity"
export SINGULARITYENV_SLURM_TMPDIR="$work" SINGULARITYENV_TMPDIR="$TMPDIR"
export SINGULARITYENV_LIBFFI_TMPDIR="$work/ffi" SINGULARITYENV_PYTHONPYCACHEPREFIX="$work/pycache"
export SINGULARITYENV_HF_HOME="$work/hf" SINGULARITYENV_TORCH_HOME="$work/torch"
export SINGULARITYENV_XDG_CACHE_HOME="$work/cache" SINGULARITYENV_CUDA_CACHE_PATH="$work/cuda"
export SINGULARITYENV_TRITON_CACHE_DIR="$work/triton" SINGULARITYENV_MPLCONFIGDIR="$work/mpl"
export SINGULARITYENV_HOME="$work/home" SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1
export SINGULARITYENV_PYTHONNOUSERSITE=1 SINGULARITYENV_PYTHONPATH="$bundle"
export SINGULARITYENV_HF_HUB_OFFLINE=1 SINGULARITYENV_OMP_NUM_THREADS=1
export SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=1
export SINGULARITYENV_PREEMPT_FILE="$work/preempt" SINGULARITYENV_SLURM_JOB_ID="$SLURM_JOB_ID"
export SINGULARITYENV_SOURCE_SHA256="$SOURCE_SHA256" SINGULARITYENV_UPLOAD_SHA256="$UPLOAD_SHA256"
state="$root/state"
mkdir -p "$state"
monitor_gpu() {
    local util used total n=0 sum=0
    while read -r util used total < <(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | tr -d ','); do
        sum=$((sum+util)); n=$((n+1))
        printf '%s,%s,%s,%s,%s\n' "$(date -Is)" "$util" "$used" "$total" "$((sum/n))"
        sleep 60
    done
}
monitor_gpu >> "$root/gpu-monitor.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
trap 'touch "$work/preempt"' TERM
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python
singularity exec --nv -B /scratch/lg154:/scratch/lg154:ro -B "$root:$root:ro" -B "$state:$state" \
    -B "$work:$work" --pwd "$work" "$image" "$py" -u -m token_field.gate1b0_eval \
    --device cuda --data "$root/oq01_gate1b0_data.tar" --dino "$root/dinov2_vitb14_pretrain.pth" \
    --out "$work/out" --checkpoint "$state/progress.json" &
worker=$!
status=0
while true; do
    wait "$worker" && break
    status=$?
    if [[ $status -gt 128 ]] && kill -0 "$worker" 2>/dev/null; then
        status=0
        continue
    fi
    break
done
if [[ $status == 75 ]]; then
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
fi
[[ $status == 0 ]]
staging=$(mktemp -d "$root/.publish.XXXXXXXX")
cp "$work/out/gate1b0_summary.json" "$staging/"
(cd "$staging" && sha256sum gate1b0_summary.json > results.sha256 && sha256sum --strict -c results.sha256)
[[ $(find "$root" -type f | wc -l) -lt 30 ]]
mv -T "$staging" "$root/results"
