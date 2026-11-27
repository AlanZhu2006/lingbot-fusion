#!/bin/bash
#SBATCH --job-name=tf_gate1a_001
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --open-mode=append
set -euo pipefail
[[ $(id -un) == yz11502 ]]
umask 077
root=/scratch/yz11502/Research/token_field_gate1a_20261126_001
bundle="$root/bundle"
cd "$root"
[[ -z $(find "$bundle" -perm /222 -print -quit) ]]
[[ $(sha256sum bundle/SOURCE_BUNDLE.sha256 | cut -d' ' -f1) == "${SOURCE_SHA256:?}" ]]
[[ $(sha256sum uploads.sha256 | cut -d' ' -f1) == "${UPLOAD_SHA256:?}" ]]
sha256sum -c uploads.sha256
(cd "$bundle" && sha256sum -c SOURCE_BUNDLE.sha256)
# A restart can reuse an already published, verified result directory.
if [[ -d results ]]; then
    (cd results && sha256sum -c results.sha256)
    exit 0
fi
export SLURM_TMPDIR="${SLURM_TMPDIR:-$(mktemp -d "/tmp/gate1a.${SLURM_JOB_ID}.XXXXXXXX")}"
work=$(mktemp -d "$SLURM_TMPDIR/gate1a.XXXXXXXX")
export TMPDIR="$work/tmp" SINGULARITY_TMPDIR="$work/tmp" SINGULARITY_CACHEDIR="$work/container-cache"
export SINGULARITYENV_TMPDIR="$TMPDIR" SINGULARITYENV_LIBFFI_TMPDIR="$work/ffi"
export SINGULARITYENV_PYTHONPYCACHEPREFIX="$work/pycache" SINGULARITYENV_HF_HOME="$work/hf"
export SINGULARITYENV_TORCH_HOME="$work/torch" SINGULARITYENV_XDG_CACHE_HOME="$work/cache"
export SINGULARITYENV_CUDA_CACHE_PATH="$work/cuda" SINGULARITYENV_TRITON_CACHE_DIR="$work/triton"
export SINGULARITYENV_MPLCONFIGDIR="$work/mpl" SINGULARITYENV_HOME="$work/home"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1 SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_PYTHONPATH="$bundle" SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_OMP_NUM_THREADS=4 SINGULARITYENV_OPENBLAS_NUM_THREADS=1
mkdir -p "$TMPDIR" "$SINGULARITY_CACHEDIR" "$work"/{ffi,pycache,hf,torch,cache,cuda,triton,mpl,home,out}
gpu_log="$root/gpu-${SLURM_JOB_ID}.csv"
nvidia-smi --query-gpu=timestamp,name,uuid,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv -l 5 >>"$gpu_log" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
trap 'exit 143' TERM
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python
singularity exec --nv -B /scratch/lg154:/scratch/lg154:ro -B "$root:$root:ro" -B "$work:$work" --pwd "$work" \
  "$image" "$py" -u -m token_field.gate1a_eval --device cuda --data "$root/oq01_gate1a_data.tar" \
  --dino "$root/dinov2_vitb14_pretrain.pth" --salad "$root/dino_salad.ckpt" --out "$work/out"
(cd "$work/out" && sha256sum gate1a_summary.json gate1a_pairs.json gate1a_pca.npz > results.sha256)
staging=$(mktemp -d "$root/.publish.XXXXXXXX")
cp "$work"/out/* "$staging/"
(cd "$staging" && sha256sum -c results.sha256)
mv -T "$staging" "$root/results"
[[ $(find "$root" -type f | wc -l) -lt 30 ]]
