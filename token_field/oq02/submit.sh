#!/bin/bash
# The exclusive remote lock also covers a dropped SSH channel after acceptance.
set -euo pipefail
test "$(id -un)" = yz11502
cd /scratch/yz11502/Research/oq02-lingbot-20261129
umask 077
(cd bundle && sha256sum --strict -c SOURCE_BUNDLE.sha256)
chmod -R a-w bundle
test -z "$(find bundle -perm /222 -print -quit)"
test ! -e jobid
sbatch --test-only bundle/export.sbatch > test-only.log 2>&1
cat test-only.log
mkdir submission.lock
sbatch --parsable bundle/export.sbatch > jobid
read -r job < jobid
scontrol show job -dd "$job" > scontrol.log
squeue -j "$job" -o '%i|%u|%P|%T|%R|%M|%l' > squeue.log
python3 - <<'PY'
import hashlib,json,os
from pathlib import Path
read=lambda s: Path(s).read_text().strip()
with open('submission_receipt.tmp','x') as f:
    json.dump(dict(job_id=read('jobid'),bundle_manifest_sha256=hashlib.sha256(Path('bundle/SOURCE_BUNDLE.sha256').read_bytes()).hexdigest(),test_only=read('test-only.log'),scontrol=read('scontrol.log'),squeue=read('squeue.log')),f,indent=2)
    f.flush()
    os.fsync(f.fileno())
os.replace('submission_receipt.tmp','submission_receipt.json')
PY
cat submission_receipt.json
