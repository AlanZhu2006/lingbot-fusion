"""Run the predeclared cases once, with bounded heavy-job concurrency."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

OUT = Path(__file__).resolve().parents[2] / "runs/stage1-diag2-20261128"


def series(jobs):
    for arm, case in jobs:
        dest = OUT / arm
        dest.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        with (dest / (case + ".log")).open("x") as log:
            try:
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "token_field.stage1_diag2.campaign", arm, case],
                    stdout=log, stderr=subprocess.STDOUT,
                    timeout=10800 if arm == "D4-b" else None)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = "3h timeout"
        status = dict(arm=arm, case=case, exit=code, process_wall_s=perf_counter() - started)
        (dest / (case + ".status.json")).write_text(json.dumps(status) + "\n")
        print(status, flush=True)
        if code and arm == "D4-b":
            break


def main():
    assert json.loads((OUT / "control_check.json").read_text())["all_arrays_bitwise"]
    jobs = [("D3", f"oq01_A{a}_{r}") for a in (1, 8) for r in ("64r","16r","8r","4r","8r-burst")]
    jobs += [(f"D5/{dt:+d}ms", "oq01_A1_64r") for dt in (-20,-10,-5,5,10,20)]
    heavy = lambda arm: [(arm, f"oq01_A1_{r}r") for r in (64,16,8)]
    # Keep one fine-grid case and at most two high-budget cases in memory.
    groups = [heavy("D4-b"), heavy("D4-a")[::2], heavy("D4-a")[1::2]]
    groups += [[j] for j in jobs]
    with ThreadPoolExecutor(max_workers=9) as pool:
        list(pool.map(series, groups))


if __name__ == "__main__":
    main()
