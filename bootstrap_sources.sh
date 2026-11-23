#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
import json
from pathlib import Path
import subprocess
lock=json.loads(Path("assets.lock.json").read_text())
Path("third_party").mkdir(exist_ok=True)
for name, meta in lock["repositories"].items():
    dest=Path("third_party") / name
    if not dest.exists():
        subprocess.run(["git","clone","--filter=blob:none","--no-checkout",meta["url"],str(dest)],check=True)
        subprocess.run(["git","-C",str(dest),"checkout",meta["commit"]],check=True)
    at=subprocess.check_output(["git","-C",str(dest),"rev-parse","HEAD"],text=True).strip()
    if at!=meta["commit"]:
        raise RuntimeError(f"{dest}: expected {meta['commit']}, found {at}")
folder=Path("weights")
folder.mkdir(exist_ok=True)
manifest=folder/"upstream.json"
if manifest.exists() and json.loads(manifest.read_text())!=lock["checkpoints"]:
    raise ValueError("A different checkpoint manifest already exists")
if not manifest.exists():
    manifest.write_text(json.dumps(lock["checkpoints"], indent=2))
PY
python_bin=${PYTHON_BIN:-/home/asus/miniconda3/envs/lingbot-map/bin/python}
if [[ ! -d .deps/wandb || ! -d .deps/roma ]]; then
    "$python_bin" -m pip install --target .deps wandb==0.19.11 roma==1.5.1
fi
if [[ ! -d .protobuf5/google/protobuf ]]; then
    "$python_bin" -m pip install --no-deps --target .protobuf5 protobuf==5.29.5
fi
