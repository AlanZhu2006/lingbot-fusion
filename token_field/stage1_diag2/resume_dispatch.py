"""Serial replay with Linux RSS and host headroom supervision, including launch records."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import round2

WORK = round2.OUT / "round3"
WORKER = Path(__file__).with_name("resume_worker.py")
LIMIT = 43_000_000_000
START_FREE = 46_000_000_000

def memory(path):
    fields = {}
    for line in path.read_text().splitlines():
        if line.endswith(" kB"):
            key, val = line.split(":", 1)
            fields[key] = int(val.split()[0]) * 1024
    return fields

def available():
    return memory(Path("/proc/meminfo"))["MemAvailable"]

def run(rings, budget):
    case = f"oq01_A1_{rings}r"
    folder = WORK / "D8" / str(budget)
    status = folder / f"{case}.status.json"
    if status.exists() and json.loads(status.read_text())["exit"] == 0:
        return
    assert not any(folder.glob(f"{case}.*")), case
    while available() < START_FREE:
        time.sleep(5)
    free = available()
    start = time.monotonic()
    print("launch", case, budget, "available", free, flush=True)
    with (folder / f"{case}.log").open("x") as log:
        proc = subprocess.Popen([sys.executable, "-I", "-B", str(WORKER), "D8", str(rings), str(budget)],
                                stdout=log, stderr=subprocess.STDOUT)
        peak = 0
        combined = 0
        low_free = free
        reason = None
        while proc.poll() is None:
            try:
                child = memory(Path(f"/proc/{proc.pid}/status"))
            except FileNotFoundError:
                break
            rss = child.get("VmRSS", 0)
            peak = max(peak, child.get("VmHWM", rss))
            combined = max(combined, rss + memory(Path("/proc/self/status"))["VmRSS"])
            low_free = min(low_free, available())
            if combined > LIMIT or low_free < 3_000_000_000:
                reason = "RSS or machine headroom guard"
                proc.send_signal(signal.SIGTERM)
                break
            time.sleep(0.25)
        code = proc.wait()
    row = dict(arm="D8",case=case,budget=budget,exit=code,process_wall_s=time.monotonic()-start,
               launch_available_bytes=free,minimum_available_bytes=low_free,worker_peak_rss_bytes=peak,
               max_sampled_worker_plus_supervisor_rss_bytes=combined,guard=reason,pid=proc.pid)
    with status.open("x") as out:
        json.dump(row, out, indent=2)
    print(json.dumps(row), flush=True)
    if code:
        raise SystemExit(code)

if __name__ == "__main__":
    jobs = [tuple(map(int, arg.split("/"))) for arg in sys.argv[1:]]
    for rings, budget in jobs:
        run(rings, budget)
