#!/bin/bash
#SBATCH --job-name=oq01_m0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --open-mode=append
#SBATCH --output=m0-%j.log
set -euo pipefail
umask 077
root=/scratch/yz11502/Research/token_field_gate_m0_20261127_001
[[ $(id -un) == yz11502 && "$SLURM_SUBMIT_DIR" == "$root" ]]
cd "$root"
sha256sum --strict -c inputs.sha256
export SLURM_TMPDIR=${SLURM_TMPDIR:-$(mktemp -d "/tmp/m0.${SLURM_JOB_ID}.XXXXXXXX")}
work=$(mktemp -d "$SLURM_TMPDIR/m0.XXXXXXXX")
mkdir -p "$work"/{source,data,out,tmp,home,cache,hf,torch,cuda,triton,ffi,mpl}
tar xf m0_source.tar -C "$work/source"
cmp SOURCE_BUNDLE.sha256 "$work/source/SOURCE_BUNDLE.sha256"
(cd "$work/source" && sha256sum --strict --quiet -c SOURCE_BUNDLE.sha256)
tar xf oq01_m0_data.tar -C "$work/data"
chmod -R a-w "$work/source" "$work/data"
export TMPDIR="$work/tmp" SINGULARITY_TMPDIR="$work/tmp" SINGULARITY_CACHEDIR="$work/cache"
export SINGULARITYENV_TMPDIR="$TMPDIR" SINGULARITYENV_SLURM_TMPDIR="$SLURM_TMPDIR"
export SINGULARITYENV_HOME="$work/home" SINGULARITYENV_XDG_CACHE_HOME="$work/cache"
export SINGULARITYENV_HF_HOME="$work/hf" SINGULARITYENV_TORCH_HOME="$work/torch" SINGULARITYENV_HF_HUB_OFFLINE=1
export SINGULARITYENV_CUDA_CACHE_PATH="$work/cuda" SINGULARITYENV_TRITON_CACHE_DIR="$work/triton"
export SINGULARITYENV_LIBFFI_TMPDIR="$work/ffi" SINGULARITYENV_MPLCONFIGDIR="$work/mpl"
export SINGULARITYENV_TORCHINDUCTOR_CACHE_DIR="$work/cache/inductor" SINGULARITYENV_NUMBA_CACHE_DIR="$work/cache/numba"
export SINGULARITYENV_SLURM_JOB_ID="$SLURM_JOB_ID" SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1 SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_PYTHONPATH="$work/source" SINGULARITYENV_XFORMERS_DISABLED=1 SINGULARITYENV_ABOT_RECON_NO_TQDM=1
export SINGULARITYENV_OMP_NUM_THREADS=2 SINGULARITYENV_OPENBLAS_NUM_THREADS=1 SINGULARITYENV_MKL_NUM_THREADS=2
abot=/scratch/yz11502/Research/abot_real_pilot_20260930/checkpoints/abot_recon.safetensors
pi=/scratch/yz11502/Research/model_assets/pi3x_69972d6e1c4492c/model.safetensors
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
envroot=/scratch/lg154/conda-envs/memnav
nvidia-smi --query-gpu=timestamp,name,driver_version,utilization.gpu,memory.used,memory.total --format=csv -l 60 >> gpu-monitor.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
status=0
singularity exec --cleanenv --nv -B "$envroot:$envroot:ro" -B "$work:$work" -B "$abot:$abot:ro" -B "$pi:$pi:ro" \
    --pwd "$work" "$image" "$envroot/bin/python" -Bu "$work/source/eval_m0.py" \
    --data "$work/data" --out "$work/out" --abot "$abot" --pi3x "$pi" || status=$?
if (( status == 0 )); then
    for f in windows.json ranges.npz trajectory.json trajectory.npz runtime.json; do test -s "$work/out/$f"; done
    result=results.tar
else
    result="partial.${SLURM_RESTART_COUNT:-0}.tar"
fi
(cd "$work/out" && tar cf "$root/$result.tmp" .)
mv "$result.tmp" "$result"
sha256sum "$result" > "$result.sha256"
[[ $(find "$root" -type f | wc -l) -lt 30 ]]
exit "$status"
