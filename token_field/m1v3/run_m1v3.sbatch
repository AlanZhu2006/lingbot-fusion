#!/bin/bash
#SBATCH --job-name=metric-abot-v3
#SBATCH --account=torch_pr_50_tandon_advanced
#SBATCH --partition=h200,b200_tandon_prem,b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --comment="preemption=yes;requeue=true"
#SBATCH --requeue
#SBATCH --signal=B:TERM@120
#SBATCH --open-mode=append
#SBATCH --output=m1v3-%j.log
set -euo pipefail
umask 077
run=$(realpath "${SLURM_SUBMIT_DIR:?}")
bundle=${M1V3_BUNDLE_DIR:-$run}
if [[ ! -f "$bundle/m1v3_source.tar" && -f "$bundle/bundle/m1v3_source.tar" ]]; then
    bundle="$bundle/bundle"
fi
packet=/scratch/yz11502/Research/token_field_gate_m1_20261127_002/oq01_m1_data.tar
data=/scratch/yz11502/Research/abot_real_pilot_20260930
weights="$data/checkpoints/abot_recon.safetensors"
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python
work=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/m1v3.${SLURM_JOB_ID:?}.XXXXXXXX")
export SLURM_TMPDIR="$work"
out="$run/m1v3"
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
mkdir -p "$out" "$work"/{src,tmp,ffi,pycache,cache,mpl,triton,cuda,home}
(cd "$bundle" && sha256sum --strict -c SOURCE_BUNDLE.sha256)
printf '%s  %s\n' 7c25af509bc3d3514893a7632d99d895e755f65b60bb2c53881e7ce4d2ca333a "$packet" | sha256sum --strict -c -
tar -xf "$bundle/m1v3_source.tar" -C "$work/src"
(cd "$work/src" && sha256sum --quiet --strict -c SOURCE_BUNDLE.sha256)
export SINGULARITY_TMPDIR="$work/tmp" SINGULARITY_CACHEDIR="$work/cache"
export TMPDIR="$work/tmp" LIBFFI_TMPDIR="$work/ffi" PYTHONPYCACHEPREFIX="$work/pycache"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HOME="$work/cache/hf" MPLCONFIGDIR="$work/mpl"
export XDG_CACHE_HOME="$work/cache" TORCH_HOME="$work/cache/torch" CUDA_CACHE_PATH="$work/cuda"
export TRITON_CACHE_DIR="$work/triton" PYTHONNOUSERSITE=1 PYTHONPATH="$work/src"
export ABOT_RECON_NO_TQDM=1 XFORMERS_DISABLED=1
for var in SLURM_TMPDIR TMPDIR LIBFFI_TMPDIR PYTHONPYCACHEPREFIX OMP_NUM_THREADS MKL_NUM_THREADS OPENBLAS_NUM_THREADS HF_HUB_OFFLINE HF_HOME MPLCONFIGDIR XDG_CACHE_HOME TORCH_HOME CUDA_CACHE_PATH TRITON_CACHE_DIR PYTHONNOUSERSITE PYTHONPATH ABOT_RECON_NO_TQDM XFORMERS_DISABLED; do
    export "SINGULARITYENV_${var}=${!var}"
done
if [[ -n ${CUDA_VISIBLE_DEVICES:-} ]]; then export SINGULARITYENV_CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES"; fi
container=(singularity exec --cleanenv --nv --home "$work/home" -B /scratch/lg154 -B /scratch/yz11502 -B "$work:$work" --pwd "$work/src" "$image")
gpu=$("${container[@]}" "$py" - <<'PYTHON'
import ctypes
import uuid
cuda = ctypes.CDLL("libcuda.so.1")
dev = ctypes.c_int()
raw = (ctypes.c_ubyte * 16)()
for rc in (cuda.cuInit(0), cuda.cuDeviceGet(ctypes.byref(dev), 0),
           cuda.cuDeviceGetUuid(ctypes.byref(raw), dev)):
    if rc:
        raise RuntimeError(f"allocated GPU lookup failed ({rc})")
print("GPU-" + str(uuid.UUID(bytes=bytes(raw))))
PYTHON
)
nvidia-smi -i "$gpu" --query-gpu=timestamp,uuid,utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 60 >> "$out/gpu-monitor.csv" &
monitor=$!
invoke() {
    boundary
    "${container[@]}" bash -c '
        echo "$$" > "$SLURM_TMPDIR/worker.pid"
        [[ ! -e "$SLURM_TMPDIR/stop" ]] || exit 75
        exec "$@"
    ' _ "$py" -u "$@" &
    local child=$! rc=0
    wait "$child" || rc=$?
    if (( stopping )); then
        while kill -0 "$child" 2>/dev/null; do wait "$child" || true; done
    fi
    rm -f "$work/worker.pid"
    boundary
    return "$rc"
}
if [[ ! -f "$out/train/last.pt" ]]; then
    resume=()
    if [[ -f "$out/train/resume.pt" ]]; then resume=(--resume); fi
    invoke -m token_field.m1v3.train_m1v3 --data_root "$data" --weights "$weights" --output "$out/train" "${resume[@]}"
fi
invoke -m token_field.m1v3.eval_m1v3 --suite all --checkpoint "$out/train/last.pt" --data_root "$data" --weights "$weights" --packet "$packet" --output "$out/eval/all.json"
boundary
[[ $(find "$out/eval/meshes" -name '*.npz' | wc -l) -eq 13 ]]
[[ $(find "$out/eval/traces" -name '*.npz' | wc -l) -eq 2 ]]
kill "$monitor" 2>/dev/null || true
wait "$monitor" 2>/dev/null || true
monitor=
cd "$run"
tar -cf m1v3_results.tar.tmp -C "$out" train/last.pt train/steps.jsonl eval gpu-monitor.csv
mv m1v3_results.tar.tmp m1v3_results.tar
sha256sum m1v3_results.tar > m1v3_results.tar.sha256.tmp
mv m1v3_results.tar.sha256.tmp m1v3_results.tar.sha256
sha256sum --strict -c m1v3_results.tar.sha256
boundary
