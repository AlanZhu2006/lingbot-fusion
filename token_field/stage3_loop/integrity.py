"""Record and check the protected D2 trees, inputs and the sealed S3-0 study."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/"runs"
OUT=RUN/"s31-pnploop-20261129"
D2=RUN/"stage1-diag-20261128/D2"
DIAG2=RUN/"stage1-diag2-20261128"
S30=RUN/"s30-loopmeas-20261129"
RGB=RUN/"stage2-s22-torch-20261129/bundle_s22/oq01_rgb.tar"
ROOTS=[ROOT/"token_field"/f for f in ("stage0_implicit","stage0_lingbot_v2","stage1_operator1","stage1_diag","stage1_diag2","stage2_memory")]
ROOTS += [D2.parent,RUN/"stage1-operator1-cpu-v2",DIAG2,S30]
EXTRA=[RGB,RUN/"token-field-gate-m1/oq01_m1_data.tar",ROOT/"late_loop/visits.py",ROOT/"token_surface/loop_backend.py",ROOT/"token_surface/registration.py"]

def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as fp:
        for x in iter(lambda:fp.read(1<<20),b""): h.update(x)
    return h.hexdigest()

def inventory(phase):
    files=sorted({p for d in ROOTS for p in d.rglob("*") if p.is_file() or p.is_symlink()}|set(EXTRA))
    names=[str(p.relative_to(ROOT)) for p in files]
    lines=[(digest(p) if not p.is_symlink() else hashlib.sha256(os.readlink(p).encode()).hexdigest())+"  "+n+"\n" for p,n in zip(files,names)]
    target=OUT/f"protected-{phase}.sha256"
    with target.open("x") as f: f.writelines(lines)
    result=dict(files=len(files),roots=[str(p.relative_to(ROOT)) for p in ROOTS],extra=[str(p.relative_to(ROOT)) for p in EXTRA],digest=digest(target))
    if phase=="after":
        result["identical"]=target.read_bytes()==(OUT/"protected-before.sha256").read_bytes()
        assert result["identical"],"protected inventory changed"
        (OUT/"integrity.json").write_text(json.dumps(result,indent=2)+"\n")
    print(phase,len(files),result['digest'],flush=True)

if __name__=="__main__":
    inventory(sys.argv[1])
