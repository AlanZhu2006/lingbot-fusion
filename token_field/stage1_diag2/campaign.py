"""Single-case process. Use the memnav interpreter with the archived numerical ABI."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/stage1-diag2-20261128"
D2 = ROOT / "runs/stage1-diag-20261128/D2"
REFERENCE = "oq01_A1_8r"

# Binary-identical floating-point replay needs D2's NumPy/OpenBLAS build.
# Its OpenCV build is compatible with NumPy 2. Both are read-only imports.
archive_site = "/home/asus/miniconda3/envs/lingbot-map/lib/python3.10/site-packages"
sys.path.insert(0, archive_site)
import numpy as np
import cv2
sys.path.remove(archive_site)
from token_field.stage1_diag import assets
assets.OUT = OUT
assets.ART = OUT / "inputs"
from token_field.stage1_diag import replay, run_stage1, vce_graph


def frozen_calibration():
    data = json.loads((OUT / "inputs/visual_calibration.json").read_text())
    return np.asarray(data["visual_joint_second_moment"]), data["depth_log_sd"], data["calibration_clips"]


def clock_only(name):
    assert name == "oq01"
    with np.load(D2 / (REFERENCE + ".npz")) as f:
        return f["cam0_id"].tolist(), f["t"]


def compare_archives(one, two):
    with np.load(one) as a, np.load(two) as b:
        arrays = {}
        for key in sorted(set(a.files) | set(b.files)):
            if key not in a or key not in b:
                arrays[key] = {"identical": False, "missing_from": "new" if key not in a else "reference"}
                continue
            x, y = a[key], b[key]
            hx, hy = [hashlib.sha256(z.tobytes()).hexdigest() for z in (x, y)]
            same_layout = x.dtype == y.dtype and x.shape == y.shape
            arrays[key] = dict(identical=same_layout and hx == hy, dtype=str(x.dtype),
                               shape=x.shape, new_sha256=hx, reference_sha256=hy)
        return dict(all_arrays_bitwise=all(x["identical"] for x in arrays.values()), arrays=arrays)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm")
    parser.add_argument("case")
    args = parser.parse_args()
    assert not os.environ["CUDA_VISIBLE_DEVICES"] and sys.dont_write_bytecode
    assert all(os.environ[k] == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
    case = next(c for c in run_stage1.cases() if run_stage1.label(c) == args.case)
    from token_field.stage1_diag import event_graph_map
    event_graph_map.development = frozen_calibration
    assets.packet = clock_only  # scorer keeps original packet function and checks the clocks
    dest = OUT / args.arm
    dest.mkdir(exist_ok=True)
    graph = vce_graph.VarianceGraph
    if args.arm == "control":
        assert args.case == REFERENCE
    else:
        assert json.loads((OUT / "control_check.json").read_text())["all_arrays_bitwise"]
        from .interventions import configure
        graph = configure(args.arm, case, dest)
    replay.EventGraphMAP = partial(graph, path=dest / (args.case + ".windows.jsonl"))
    start = perf_counter()
    key, result = run_stage1.run(case, dest)
    result["wall_s"] = perf_counter() - start
    run_stage1.write(dest / (key + ".json"), result)
    if args.arm == "control":
        check = compare_archives(dest / (key + ".npz"), D2 / (key + ".npz"))
        check.update(case=key, executable=sys.executable, numpy=np.__version__,
                     numpy_path=np.__file__, wall_s=result["wall_s"])
        run_stage1.write(OUT / "control_check.json", check)
        if not check["all_arrays_bitwise"]:
            sys.exit("Control mismatch. Campaign stopped.")


if __name__ == "__main__":
    main()
