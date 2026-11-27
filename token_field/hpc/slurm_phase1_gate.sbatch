#!/bin/bash
#SBATCH --job-name=tf1_gate_001
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=TERM@180
#SBATCH --open-mode=append
set -euo pipefail
[[ $(id -un) == yz11502 ]]
umask 077
start=$SECONDS
RUN_ROOT=/scratch/yz11502/Research/token_field_phase1_gate_20261124_001
BUNDLE_DIR="$RUN_ROOT/bundle"
out="$RUN_ROOT/outputs"
cd "$BUNDLE_DIR"
[[ -d $out && -w $out && ! -e $out/completion.json ]]
[[ $(sha256sum SOURCE_BUNDLE.sha256 | cut -d' ' -f1) == "${SOURCE_SHA256:?}" ]]
(cd "$BUNDLE_DIR" && sha256sum -c SOURCE_BUNDLE.sha256)
[[ -z $(find "$BUNDLE_DIR" -perm /222 -print -quit) ]]
# Some Torch nodes expose only /tmp. Allocate a private node-local job root there.
export SLURM_TMPDIR="${SLURM_TMPDIR:-$(mktemp -d "/tmp/tf1.${SLURM_JOB_ID}.XXXXXXXX")}"
work=$(mktemp -d "$SLURM_TMPDIR/tf1.XXXXXXXX")
export TMPDIR="$work/tmp" LIBFFI_TMPDIR="$work/ffi" PYTHONPYCACHEPREFIX="$work/pycache"
mkdir -m 700 "$TMPDIR" "$LIBFFI_TMPDIR" "$PYTHONPYCACHEPREFIX"
df -h "$work"
export SINGULARITYENV_TMPDIR="$TMPDIR" SINGULARITYENV_LIBFFI_TMPDIR="$LIBFFI_TMPDIR"
export SINGULARITYENV_PYTHONPYCACHEPREFIX="$PYTHONPYCACHEPREFIX"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1 SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_PYTHONPATH="$BUNDLE_DIR" SINGULARITYENV_OPENBLAS_NUM_THREADS=1
export SINGULARITYENV_OMP_NUM_THREADS=1 SINGULARITYENV_CUBLAS_WORKSPACE_CONFIG=:4096:8
export SINGULARITYENV_XDG_CACHE_HOME="$work/cache" SINGULARITYENV_CUDA_CACHE_PATH="$work/cuda"
export SINGULARITYENV_SOURCE_SHA256="$SOURCE_SHA256"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv | tee "$out/gpu.csv"
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python
# timeout signals the whole command group, including the checkpointing trainer.
timeout --kill-after=60s "$((1500-SECONDS+start))s" singularity exec --nv \
  -B /scratch/lg154 -B /scratch/yz11502 -B "$work:$work" --pwd "$BUNDLE_DIR" \
  "$image" "$py" -u -m token_field.hpc.gate "$out"
[[ $(find "$RUN_ROOT" -type f | wc -l) -lt 50 ]]
(cd "$out" && sha256sum -c completion.sha256)
