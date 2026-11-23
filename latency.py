"""Warm per-module timings on five support events; excludes sensor IO and loop retrieval."""

import argparse
import json
from pathlib import Path
import statistics
import time
import numpy as np
import torch

from native_ttt import Event, ROOT, commit, load_head
from train import Reader, adapt
from visual_proposals import load_teacher, teacher_geometry


def timed(f, cuda):
    if cuda:
        torch.cuda.synchronize()
    start = time.perf_counter()
    f()
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    cases = [
        Event(a.root, f) for f in sorted((a.root / "prepared").glob("train_*"))[::2]
    ]
    rdr = Reader().eval()
    rdr.load_state_dict(torch.load(a.root / "fit-lidar/reader.pt", weights_only=True))
    head = load_head(ROOT / "weights/lingbot-map.pt")
    basis = torch.load(
        a.root / "fit-native-lidar/directions.pt", weights_only=True
    ).cuda()
    opt = json.loads((a.root / "fit-native-lidar/results.json").read_text())
    teacher = load_teacher(ROOT / "weights/V1.1.pth")
    timings = {"analytic_cpu_ms": [], "native_gpu_ms": [], "teacher_window_gpu_ms": []}
    for e in [cases[0]] + cases:
        with np.load(a.root / "events" / e.name / "observations.npz") as data:
            rgb = data["rgb"]
        with torch.no_grad():
            cheap = timed(lambda: adapt(rdr, e.data, "lidar"), False)
        train = timed(
            lambda: commit(head, e, basis, opt["selected_rate"], opt["steps"], "lidar"),
            True,
        )
        with torch.inference_mode():
            look = timed(lambda: teacher_geometry(teacher, rgb), True)
        for values, record in zip(timings.values(), (cheap, train, look)):
            values.append(record)
    timings = {k: v[1:] for k, v in timings.items()}
    out = dict(
        events=[e.name for e in cases],
        gpu=torch.cuda.get_device_name(0),
        cpu_threads=torch.get_num_threads(),
        details=timings,
        median_ms={k: statistics.median(v) for k, v in timings.items()},
    )
    (a.root / "latency.json").write_text(json.dumps(out, indent=2))
    print(out["median_ms"])
