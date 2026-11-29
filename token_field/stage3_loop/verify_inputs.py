"""Read only candidate measurements, sensor observations and D2 archives."""
import json
import os
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs"
OUT = RUN / "s34-verify-dev-20261129"
OQ02 = RUN / "oq02-heldout-20261129"
S32 = RUN / "s32-pgo-20261129/reanchor"
RINGS = (64, 16, 8, 4, 0)
STAGES = {"oq01": RUN / "long-oxford", "oq02": RUN / "long-oxford-oq02"}
ART = {"oq01": RUN / "stage0-lingbot-v2-h200/artifacts", "oq02": OQ02 / "artifacts"}


def cpu():
    assert sys.executable == "/home/asus/miniconda3/envs/lingbot-map/bin/python" and sys.dont_write_bytecode
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert all(os.environ[k] == "1" for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"))
    if shutil.disk_usage(OUT).free < 5 * 1024**3:
        raise OSError("Disk floor reached")


def d2_path(session, ring):
    if session == "oq01":
        return RUN / "stage1-diag-20261128/D2" / f"oq01_A1_{ring}r.npz"
    return OQ02 / f"d2/{ring}r.npz"


def candidates(ring):
    queries = json.loads((OQ02 / f"p2/{ring}r.queries.json").read_text())
    rows = []
    for item in queries:
        w = item["winner"]
        assert w["accepted"] and w["query"] == item["query"]
        rows.append(dict(query_session="oq02", old_session=w["route"], old=w["old"], query=w["query"],
                         T=w["T"], sigma2=w["sigma2_px2"], inliers=w["inliers"]))
    prior = json.loads((S32 / f"oq01_A1_{ring}r.graph.json").read_text())
    pnp = prior["pnp"]
    rows.append(dict(query_session="oq01", old_session="oq01", old=prior["old"], query=prior["current"],
                     T=prior["loop_pose"], sigma2=pnp["sigma2_px2"], inliers=pnp["inliers"]))
    assert len(rows) == 36 and (rows[-1]["old"], rows[-1]["query"]) == (36, 300)
    for row in rows:
        row["id"] = f"{row['old_session']}_{row['old']}-{row['query_session']}_{row['query']}-{ring}r"
        row["ring"] = ring
    return rows


def save(path, obj):
    cpu()
    tmp = path.with_suffix(".partial")
    with tmp.open("x") as f:
        json.dump(obj, f, allow_nan=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    assert not path.exists()
    os.replace(tmp, path)
