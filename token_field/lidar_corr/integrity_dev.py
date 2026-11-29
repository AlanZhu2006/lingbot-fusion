"""Content and path-set audit of the frozen dev studies and source."""
import hashlib
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
runs = root / "runs"
out = runs / "s35-lidarcorr-dev-20261129"
trees = [root / "token_field" / n for n in ("stage0_implicit", "stage0_lingbot_v2", "stage1_diag", "stage1_diag2", "stage1_operator1", "stage2_memory","stage3_loop","oq02")]
trees += [runs / n for n in ("stage1-operator1-cpu-v2","stage1-diag-20261128","stage1-diag2-20261128","oq02-heldout-20261129","long-oxford-oq02","s30-loopmeas-20261129","s31-pnploop-20261129","s32-pgo-20261129","s33-pgo-helmert-20261129","s34-verify-dev-20261129","long-oxford/input","long-oxford/raw")]
cache = {}
def digest(p):
    key = (p.stat().st_dev,p.stat().st_ino)
    if key not in cache:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda:f.read(4<<20), b""):
                h.update(block)
        cache[key]=h.hexdigest()
    return cache[key]
def inventory():
    records={}
    for tree in trees:
        for p in sorted(tree.rglob("*")):
            if tree.name=="stage3_loop" and p.name.startswith("s35_"):
                continue
            if p.is_symlink():
                val = "link "+os.readlink(p)
            elif p.is_file():
                try:
                    val = digest(p)
                except PermissionError:
                    s=p.stat()
                    val=f"unreadable metadata {s.st_size} {s.st_mtime_ns} {s.st_ctime_ns}"
            else:
                continue
            records[str(p.relative_to(root))]=val
    return records
if __name__=="__main__":
    phase=sys.argv[1]
    records=inventory()
    dst=out/f"dev_protected_{phase}.json"
    with dst.open("x") as f:
        json.dump({"study":"dev","files":records}, f, sort_keys=True,indent=1)
    if phase=="after":
        assert records==json.loads((out/"dev_protected_before.json").read_text())["files"]
    print("dev",phase,len(records))
