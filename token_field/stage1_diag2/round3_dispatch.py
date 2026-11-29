"""Exclusive per-case launches. Each planned case runs at most once."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

SCRIPT=Path(__file__).resolve().with_name("round3_run.py")
OUT=SCRIPT.parents[2]/"runs/stage1-diag2-20261128/round3"


def run(job):
    rings,budget=job
    dest=OUT/"D8"/str(budget)
    dest.mkdir(parents=True,exist_ok=True)
    case=f"oq01_A1_{rings}r"
    with (dest/f"{case}.log").open("x") as log:
        t=perf_counter()
        proc=subprocess.run([sys.executable,"-I","-B",str(SCRIPT),"D8",str(rings),str(budget)],
                            stdout=log,stderr=subprocess.STDOUT)
    row=dict(arm="D8",case=case,budget=budget,exit=proc.returncode,process_wall_s=perf_counter()-t)
    with (dest/f"{case}.status.json").open("x") as f:
        json.dump(row,f)
    print(json.dumps(row),flush=True)
    return proc.returncode


if __name__=="__main__":
    assert sys.executable=="/home/asus/miniconda3/envs/lingbot-map/bin/python"
    assert json.loads((OUT/"control/control_check.json").read_text())["permitted"]
    jobs=[(64,6144),(16,6144),(64,1536),(16,1536),(8,1536),(4,1536)]
    with ThreadPoolExecutor(max_workers=5) as pool:
        codes=list(pool.map(run,jobs))
    sys.exit(int(any(codes)))
