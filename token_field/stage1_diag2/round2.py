"""Direct-file entry point, bootstrapped in the archived interpreter."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

ENV = Path("/home/asus/miniconda3/envs/lingbot-map")
assert Path(sys.executable) == ENV / "bin/python" and sys.dont_write_bytecode
assert np.__version__ == "2.2.6" and Path(np.__file__).is_relative_to(ENV)
assert all("site-packages" not in p or Path(p).is_relative_to(ENV) for p in sys.path)
assert not os.environ["CUDA_VISIBLE_DEVICES"]
assert all(os.environ[k] == "1" for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"))
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from token_field.stage1_diag import assets
OUT = ROOT / "runs/stage1-diag2-20261128"
D2 = ROOT / "runs/stage1-diag-20261128/D2"
CONTROL = "control_lingbotenv"
CASE = "oq01_A1_8r"
assets.ART, assets.OUT = OUT / "inputs", OUT
from token_field.stage1_diag import event_graph_map, replay, run_stage1, vce_graph
from token_field.stage1_diag2.interventions import configure


def clock_only(name):
    assert name == "oq01"
    with np.load(D2 / f"{CASE}.npz") as z:
        return z["cam0_id"].tolist(), z["t"]


def frozen_calibration():
    p = json.loads((OUT / "inputs/visual_calibration.json").read_text())
    return np.array(p["visual_joint_second_moment"]), p["depth_log_sd"], p["calibration_clips"]


def control_check(dest, scores):
    with np.load(dest / f"{CASE}.npz") as a, np.load(D2 / f"{CASE}.npz") as b:
        arrays = {}
        for k in sorted(set(a.files) | set(b.files)):
            if k not in a or k not in b:
                arrays[k] = {"identical": False, "one_archive_only": True}
                continue
            x, y = a[k], b[k]
            hx, hy = [hashlib.sha256(z.tobytes()).hexdigest() for z in (x, y)]
            arrays[k] = dict(identical=x.dtype == y.dtype and x.shape == y.shape and hx == hy,
                             control_sha256=hx, archived_sha256=hy, dtype=str(x.dtype), shape=x.shape)
            if np.issubdtype(x.dtype, np.floating) and x.shape == y.shape:
                arrays[k]["max_abs_difference"] = float(np.max(np.abs(x-y)))
    archive = json.loads((D2 / f"{CASE}.json").read_text())
    deltas = {}
    for stream in ("live","map"):
        ref, row = archive[stream], scores[stream]
        for k in row:
            if isinstance(row[k],dict):
                for unit, value in row[k].items():
                    deltas[f"{stream}/{k}/{unit}"] = value-ref[k][unit]
            else:
                deltas[f"{stream}/{k}"] = row[k]-ref[k]
    magnitude = max(abs(v) for k,v in deltas.items() if k.endswith(("ate_m","rpe10/m","rpe50/m")))
    exact = all(item["identical"] for item in arrays.values())
    check = dict(case=CASE, arrays=arrays, all_arrays_bitwise=exact, metric_deltas=deltas,
                 max_abs_ate_rpe_delta_m=magnitude, permitted=magnitude <= 1e-6,
                 deviation=not exact, executable=sys.executable, numpy=np.__version__, numpy_path=np.__file__)
    run_stage1.write(dest / "control_check.json",check)
    assert check["permitted"], check


def main():
    p = argparse.ArgumentParser()
    p.add_argument("arm")
    p.add_argument("case")
    args = p.parse_args()
    case = next(c for c in run_stage1.cases() if run_stage1.label(c) == args.case)
    dest = OUT / args.arm
    dest.mkdir(parents=True,exist_ok=True)
    assets.packet = clock_only
    event_graph_map.development = frozen_calibration
    if args.arm == CONTROL:
        assert args.case == CASE
        cls = vce_graph.VarianceGraph
    else:
        assert json.loads((OUT / CONTROL / "control_check.json").read_text())["permitted"]
        cls = configure(args.arm,case,dest)
    replay.EventGraphMAP = partial(cls,path=dest / f"{args.case}.windows.jsonl")
    start = perf_counter()
    key, row = run_stage1.run(case,dest)
    row.update(wall_s=perf_counter()-start, executable=sys.executable, numpy=np.__version__,
               numpy_path=np.__file__, imu_timestamp_offset_ms=int(args.arm.split("/")[1][:-2]) if args.arm.startswith("D5/") else 0)
    run_stage1.write(dest / f"{key}.json",row)
    if args.arm == CONTROL:
        control_check(dest,row)


if __name__ == "__main__":
    main()
