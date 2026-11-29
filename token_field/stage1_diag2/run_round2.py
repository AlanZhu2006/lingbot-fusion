"""An exclusive dispatch log plus one exclusive log per predeclared case."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

SCRIPT = Path(__file__).with_name("round2.py")
OUT = SCRIPT.resolve().parents[2] / "runs/stage1-diag2-20261128"
PYTHON = "/home/asus/miniconda3/envs/lingbot-map/bin/python"


def series(jobs):
    for arm, case in jobs:
        dest = OUT / arm
        dest.mkdir(parents=True,exist_ok=True)
        with (dest / f"{case}.log").open("x") as log:
            started = perf_counter()
            try:
                code = subprocess.run([PYTHON,"-I","-B",str(SCRIPT),arm,case],
                                      stdout=log,stderr=subprocess.STDOUT,
                                      timeout=10800 if arm=="D4-b" else None).returncode
            except subprocess.TimeoutExpired:
                code = "3h timeout"
            status = dict(arm=arm,case=case,exit=code,process_wall_s=perf_counter()-started)
        with (dest / f"{case}.status.json").open("x") as f:
            json.dump(status,f)
        print(json.dumps(status),flush=True)
        if arm=="D4-b" and code:
            break


if __name__=="__main__":
    assert sys.executable==PYTHON
    assert json.loads((OUT/"control_lingbotenv/control_check.json").read_text())["permitted"]
    rings = ("64r","16r","8r","4r","8r-burst")
    groups = [[("D4-b",f"oq01_A1_{r}") for r in rings[:3]]]
    groups += [[("D4-a",f"oq01_A1_{r}")] for r in rings[:3]]
    groups += [[("D3",f"oq01_A{a}_{r}")] for a in (1,8) for r in rings]
    groups += [[(f"D5/{d:+d}ms","oq01_A1_64r")] for d in (-20,-10,-5,5,10,20)]
    with ThreadPoolExecutor(max_workers=7) as pool:
        list(pool.map(series,groups))
