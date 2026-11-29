#!/bin/bash
# Continue an accepted evaluation after Torch releases both frozen prediction files.
set -euo pipefail
cd /home/asus/Research/revisit-geometry
run=runs/oq02-heldout-20261129
remote=/scratch/yz11502/Research/oq02-lingbot-20261129
job=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["job_id"])' "$run/submission_receipt.json")
[[ $job =~ ^[0-9]+$ ]]
ssh -O check alantorch
# Keep this single PTY attached to the existing master. A channel failure can
# restart the monitor without resubmitting the job or changing its outputs.
status_cmd='set -eu; test "$(id -un)" = yz11502; cd /scratch/yz11502/Research/oq02-lingbot-20261129; read -r job < jobid; while :; do state=$(sacct -nX -j "$job" -o State -P | head -1); printf "%s %s\n" "$(date -Is)" "$state"; case "$state" in COMPLETED) test -s out/export.sha256; exit 0;; FAILED*|CANCELLED*|TIMEOUT*|OUT_OF_MEMORY*|NODE_FAIL*) tail -40 "oq02-lingbot-$job.log"; exit 20;; esac; sleep 60; done'
if [[ ${1:-} == --recovered-manifest ]]; then
    test -s "$run/manifest_recovery.log"
    test "$(grep -c '^oq02_A[18].npz: OK$' "$run/manifest_recovery.log")" -eq 4
else
    for retry in 1 2 3; do
        rc=0
        ssh -tt -o BatchMode=yes -o ControlMaster=no alantorch "$status_cmd" || rc=$?
        if ((rc==0)); then break; fi
        if ((rc!=255 || retry==3)); then exit "$rc"; fi
        ssh -O check alantorch
    done
fi
mkdir -p "$run/artifacts"
df -B1 "$run"
avail=$(df -B1 --output=avail "$run" | tail -1)
(( avail > 5*1024**3 + 900000000 ))
scp -q -o BatchMode=yes -o ControlMaster=no "alantorch:$remote/out/export.sha256" "$run/artifacts/"
for a in 1 8; do
    df -B1 "$run"
    avail=$(df -B1 --output=avail "$run" | tail -1)
    (( avail > 5*1024**3 + 450000000 ))
    name=oq02_A$a.npz
    scp -q -o BatchMode=yes -o ControlMaster=no "alantorch:$remote/out/$name" "$run/artifacts/$name.partial"
    digest=$(awk -v name="$name" '$2==name {print $1}' "$run/artifacts/export.sha256")
    (cd "$run/artifacts" && printf '%s  %s\n' "$digest" "$name.partial" | sha256sum --strict -c -)
    mv "$run/artifacts/$name.partial" "$run/artifacts/$name"
done
scp -q -o BatchMode=yes -o ControlMaster=no "alantorch:$remote/oq02-lingbot-$job.log" "$run/torch.log"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
run_local() {
    local action=$1 rings=$2
    "$py" -B -u -m token_field.oq02.local "$action" "$rings" > "$run/$action-$rings.log" 2>&1
}
for pair in '64 16' '8 4'; do
    read -r r1 r2 <<< "$pair"
    run_local d2 "$r1" &
    worker=$!
    rc=0
    run_local d2 "$r2" || rc=$?
    wait "$worker" || rc=$?
    if ((rc!=0)); then exit "$rc"; fi
done
run_local d2 0 &
worker=$!
rc=0
for rings in 64 16 8 4; do run_local fast "$rings" || { rc=$?; break; }; done
wait "$worker" || rc=$?
if ((rc!=0)); then exit "$rc"; fi
"$py" -B -u -m token_field.oq02.loops retrieve > "$run/retrieval.log" 2>&1
for pair in '64 16' '8 4' '0'; do
    workers=()
    for rings in $pair; do
        "$py" -B -u -m token_field.oq02.loops "$rings" > "$run/graph-$rings.log" 2>&1 &
        workers+=("$!")
    done
    rc=0
    for pid in "${workers[@]}"; do wait "$pid" || rc=$?; done
    if ((rc!=0)); then exit "$rc"; fi
done
"$py" -B -m token_field.oq02.evaluate freeze
"$py" -B -m token_field.oq02.evaluate score
(cd "$run" && find . -type f ! -name outputs.sha256 ! -name executor.log -print0 | sort -z | xargs -0 sha256sum > outputs.sha256 && sha256sum --strict --quiet -c outputs.sha256)
sha256sum /home/asus/Research/codex_out/oq02_preregistration.md
