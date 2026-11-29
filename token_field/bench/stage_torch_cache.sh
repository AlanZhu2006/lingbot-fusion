#!/bin/bash
# Torch login node. Run from the directory containing the verified source bundle.
set -euo pipefail
umask 077
bundle=$(realpath "${SOTA_BUNDLE_DIR:-$PWD}")
cache=/scratch/yz11502/Research/sota_bench_cache
hub=$cache/hf_hub
deps=$cache/pydeps_tar
mkdir -p "$hub" "$deps"
exec 9>"$deps/.stage.lock"
flock -x 9
work=$(mktemp -d "$cache/.stage.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir -p "$work"/{src,site,wheels,tmp,mpl,home}
(cd "$bundle" && sha256sum --strict -c SOURCE_BUNDLE.sha256)
tar -xf "$bundle/sota_bench_source.tar" -C "$work/src"
image=/share/apps/images/cuda12.8.1-cudnn9.8.0-ubuntu24.04.2.sif
py=/scratch/lg154/conda-envs/memnav/bin/python
export SINGULARITYENV_PYTHONPATH="$work/src:$work/site"
export SINGULARITYENV_TMPDIR="$work/tmp" SINGULARITYENV_PIP_CACHE_DIR="$work/pip"
export SINGULARITYENV_PYTHONDONTWRITEBYTECODE=1 SINGULARITYENV_PYTHONNOUSERSITE=1
export SINGULARITYENV_HF_HOME="$hub" SINGULARITYENV_MPLCONFIGDIR="$work/mpl"
export SINGULARITYENV_HF_HUB_DISABLE_XET=1 SINGULARITYENV_HF_HUB_ENABLE_HF_TRANSFER=0
export SINGULARITYENV_CUDA_VISIBLE_DEVICES='' SINGULARITYENV_XFORMERS_DISABLED=1
runner=(singularity exec --cleanenv --home "$work/home" -B /scratch/lg154:/scratch/lg154:ro -B /scratch/yz11502
        --pwd "$work" "$image" "$py" -B)

# Work in the compute image to select wheels for the correct Python and glibc ABI.
# Resolve runtime dependencies against memnav. Preserve its compiled numerical stack.
# UniCeption training/visualization extras are outside the inference dependency set.
cat > "$work/runtime.txt" <<'REQ'
hydra-core==1.3.2
omegaconf==2.3.0
python-box
orjson
natsort
trimesh
plyfile
jaxtyping
timm
termcolor
evo==1.32.0
rosbags==0.10.11
einops>=0.6
safetensors
huggingface_hub
pyyaml
tqdm
REQ
"${runner[@]}" - <<'PYCONSTRAINT' > "$work/base.txt"
from importlib.metadata import version
for package in ("torch", "torchvision", "numpy", "scipy", "matplotlib", "pillow"):
    print(f"{package}=={version(package)}")
PYCONSTRAINT
"${runner[@]}" -m pip install --dry-run --report "$work/resolved.json" -c "$work/base.txt" -r "$work/runtime.txt"
"${runner[@]}" - <<'PYREQ' > "$work/needed.txt"
import json
from importlib.metadata import PackageNotFoundError, version
for item in json.load(open("resolved.json"))["install"]:
    p = item["metadata"]
    print(f"{p['name']}=={p['version']}")
try:
    installed = version("uniception")
except PackageNotFoundError:
    installed = None
if installed != "0.1.7":
    print("uniception==0.1.7")
PYREQ
if [[ -s "$work/needed.txt" ]]; then
    "${runner[@]}" -m pip wheel --no-deps -r "$work/needed.txt" --wheel-dir "$work/wheels"
    "${runner[@]}" -m pip install --no-compile --no-index --no-deps --target "$work/site" "$work"/wheels/*.whl
fi
# Save tested pydeps overlay BEFORE large HF checkpoint downloads.
tar -czf "$work/pydeps.tar.gz" -C "$work/site" .
(cd "$work" && sha256sum pydeps.tar.gz > pydeps.sha256)
mkdir -p "$deps/wheels"
cp -a "$work/wheels/." "$deps/wheels/"
mv "$work/pydeps.tar.gz" "$work/pydeps.sha256" "$deps/"

"${runner[@]}" - <<'PY'
import ast, os
from pathlib import Path
from huggingface_hub import hf_hub_download

assert os.environ.get("HF_HUB_DISABLE_XET") == "1"
src = Path("src/token_field/bench/eval_sota_oq01.py").read_text()
tree = ast.parse(src)
consts = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id in ("CHECKPOINTS", "DINO_REV"):
            consts[node.targets[0].id] = ast.literal_eval(node.value)

cache_dir = "/scratch/yz11502/Research/sota_bench_cache/hf_hub"
for repo, revision, files in consts["CHECKPOINTS"].values():
    for fname in files:
        path = hf_hub_download(repo_id=repo, filename=fname, revision=revision, cache_dir=cache_dir)
        print(repo, revision, fname, Path(path).stat().st_size, flush=True)
Path("dino_rev.txt").write_text(consts["DINO_REV"] + "\n")
PY
rev=$(cat "$work/dino_rev.txt")
curl --fail --location --retry 3 "https://codeload.github.com/facebookresearch/dinov2/tar.gz/$rev" -o "$work/dino.tar.gz"
(cd "$work" && echo 'c27dcdaf50e9fb5bbdf2bb529da357716372e19c6afab17d5350f3f0094aed4b  dino.tar.gz' | sha256sum -c -)
if [[ ! -d "$hub/dinov2-$rev" ]]; then
    tar -xzf "$work/dino.tar.gz" -C "$work"
    mv "$work/dinov2-$rev" "$hub/"
fi
export SINGULARITYENV_HF_HUB_OFFLINE=1
"${runner[@]}" - <<'PY'
import ast
from pathlib import Path
from huggingface_hub import hf_hub_download

# Login-node check MUST NOT import torch; verify offline HF snapshots and pure-Python package files only.
src = Path("src/token_field/bench/eval_sota_oq01.py").read_text()
tree = ast.parse(src)
checkpoints = None
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        if node.targets[0].id == "CHECKPOINTS":
            checkpoints = ast.literal_eval(node.value)
cache_dir = "/scratch/yz11502/Research/sota_bench_cache/hf_hub"
for repo, rev, files in checkpoints.values():
    for name in files:
        p = hf_hub_download(repo, name, revision=rev, cache_dir=cache_dir, local_files_only=True)
        assert Path(p).is_file() and Path(p).stat().st_size > 0, (repo, name, p)
for pkg in ("uniception", "hydra", "omegaconf", "timm", "trimesh"):
    found = list(Path("site").glob(f"{pkg}*"))
    assert found, f"missing staged package {pkg}"
print("PASS offline snapshots and staged pure-Python overlays (no login-node torch import)")
PY
echo "Staged $hub and $deps"
