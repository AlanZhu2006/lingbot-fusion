#!/bin/bash
#SBATCH --job-name=sota_oq01
#SBATCH --account=torch_pr_50_general
#SBATCH --partition=l40s,h100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --comment="preemption=yes;requeue=true"
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH --output=sota-oq01-%j.log
set -euo pipefail
umask 077
run=$(realpath "${SLURM_SUBMIT_DIR:?}")
bundle=$(realpath "${SOTA_BUNDLE_DIR:-$run}")
cache=/scratch/yz11502/Research/sota_bench_cache
packet=/scratch/yz11502/Research/token_field_gate_m1_20261127_002/oq01_m1_data.tar
out=$run/sota_results
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/sota.${SLURM_JOB_ID:?}.XXXXXXXX")
export SLURM_TMPDIR="$work"
launcher=
monitor=
archive=
cleanup() {
    if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi
    if [[ -n $archive ]]; then rm -f -- "$archive"; fi
    rm -rf -- "$work"
}
requeue() {
    trap '' TERM
    if [[ -n $launcher ]]; then
        kill -TERM -- "-$launcher" 2>/dev/null || true
        wait "$launcher" 2>/dev/null || true
    fi
    echo "Requeuing $SLURM_JOB_ID. Completed model JSONs are in $out."
    scontrol requeue "$SLURM_JOB_ID"
    exit 0
}
trap cleanup EXIT
trap requeue TERM
mkdir -p "$out" "$work"/{src,site,tmp,ffi,pycache,mpl,cache,home}
(cd "$bundle" && sha256sum --strict -c SOURCE_BUNDLE.sha256)
tar -xf "$bundle/sota_bench_source.tar" -C "$work/src"
(
    cd "$cache/pydeps_tar"
    flock -s 9
    sha256sum --strict -c pydeps.sha256
    tar -xzf pydeps.tar.gz -C "$work/site"
) 9<"$cache/pydeps_tar/.stage.lock"
export TMPDIR="$work/tmp" LIBFFI_TMPDIR="$work/ffi" PYTHONPYCACHEPREFIX="$work/pycache"
export HF_HOME="$cache/hf_hub" HF_HUB_OFFLINE=1
export PYTHONPATH="$work/src:$work/site" PYTHONNOUSERSITE=1
export MPLCONFIGDIR="$work/mpl" XDG_CACHE_HOME="$work/cache" XFORMERS_DISABLED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS=1
read -r SOTA_BUNDLE_SHA256 _ < "$bundle/SOURCE_BUNDLE.sha256"
for var in SLURM_TMPDIR TMPDIR LIBFFI_TMPDIR PYTHONPYCACHEPREFIX HF_HOME HF_HUB_OFFLINE PYTHONPATH PYTHONNOUSERSITE MPLCONFIGDIR XDG_CACHE_HOME XFORMERS_DISABLED OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS SOTA_BUNDLE_SHA256; do
    export "SINGULARITYENV_${var}=${!var}"
done
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python
nvidia-smi --query-gpu=timestamp,uuid,name,utilization.gpu,memory.used,memory.total --format=csv -l 60 >> "$run/sota-gpu-${SLURM_JOB_ID}.csv" &
monitor=$!
# Separate process group lets the batch-shell TERM stop the container and its worker.
setsid singularity exec --nv -B /scratch/lg154 -B /scratch/yz11502 --cleanenv --home "$work/home" -B "$work:$work" \
    -B /scratch/lg154/conda-envs/memnav:/scratch/lg154/conda-envs/memnav:ro \
    --pwd "$work/src" "$image" "$py" -B -m token_field.bench.eval_sota_oq01 \
    --models mapanything omnivggt lingbot_map lingbot_depth --packet "$packet" --cache_dir "$HF_HOME" \
    --out_dir "$out" --device cuda &
launcher=$!
wait "$launcher"
launcher=
archive=$(mktemp "$run/.sota_results.XXXXXXXX")
tar -cf "$archive" -C "$out" mapanything.json omnivggt.json lingbot_map.json lingbot_depth.json
mv "$archive" "$run/sota_results.tar"
archive=$(mktemp "$run/.sota_sha.XXXXXXXX")
(cd "$run" && sha256sum sota_results.tar) > "$archive"
mv "$archive" "$run/sota_results.tar.sha256"
archive=
(cd "$run" && sha256sum -c sota_results.tar.sha256)
