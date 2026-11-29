"""Reuse the S3-2 CPU replay with one case-specific odometry covariance scale."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from token_field.stage3_loop import integrity, s32_graph, s32_pgo, s32_run
from token_field.stage3_loop.s33_diagnosis import OUT, S32, READING, RINGS


def array_hash(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def inventory(phase):
    integrity.ROOTS = integrity.ROOTS + [S32]
    integrity.EXTRA = integrity.EXTRA + list(Path(__file__).parent.glob("s32_*.py"))
    s32_run.OUT = OUT
    s32_run.inventory(phase)


def run_case(rings):
    label = f"oq01_A1_{rings}r"
    diagnosis_file = OUT / "pre_pgo_diagnosis.json"
    diagnosis = json.loads(diagnosis_file.read_text())["cases"][str(rings)]
    scale = diagnosis["s_odo"]
    assert scale == max(1.0, diagnosis["chi2"] / 6)
    dest = OUT / "helmert"
    archive = S32 / "reanchor"
    weight_record = dest / (label + ".weights.json")
    assert not weight_record.exists() and not (dest / (label + ".npz")).exists()
    ref_receipt = json.loads((archive / (label + ".graph.json")).read_text())
    raw_archive = archive / (label + ".odom.npz")
    for name, checksum in diagnosis["input_sha256"].items():
        assert integrity.digest(integrity.ROOT / name) == checksum

    def scaled_solve(poses, edges, covariance, anchor):
        with np.load(raw_archive) as ref:
            assert anchor == 36 and covariance.shape == (301, 6, 6)
            assert np.array_equal(poses, ref["native_live"][:301])
            assert np.array_equal(edges[:-1], ref["Z"][:300])
            assert np.array_equal(covariance[:-1], ref["cov"][:300])
        assert np.array_equal(edges[-1], ref_receipt["loop_pose"])
        assert np.array_equal(covariance[-1], ref_receipt["loop_cov_right"])
        applied = covariance.copy()
        applied[:-1] *= scale
        checks = dict(s_odo=scale, odometry_edges_in_solve=300, pnp_edges_in_solve=1,
                      s32_inputs_bitwise=True, raw_odometry_sha256=array_hash(covariance[:-1]),
                      scaled_odometry_sha256=array_hash(applied[:-1]),
                      pnp_cov_sha256=array_hash(applied[-1]), diagnosis_sha256=integrity.digest(diagnosis_file))
        with weight_record.open("x") as fp:
            json.dump(checks, fp, indent=2, allow_nan=False)
            fp.write("\n")
        return s32_pgo.solve(poses, edges, applied, anchor)

    s32_graph.solve = scaled_solve
    s32_run.OUT = OUT
    s32_run.run("helmert", rings)
    # Export the graph covariance convention for all edges, including the 51
    # appended after the single solve. Preserve the original D2 marginal too.
    raw = dest / (label + ".odom.npz")
    with np.load(raw) as data, np.load(raw_archive) as ref:
        arrays = {key: data[key] for key in data.files}
        assert all(np.array_equal(val, ref[key]) for key, val in arrays.items())
    arrays["native_cov"] = arrays["cov"]
    arrays["cov"] = arrays["native_cov"] * scale
    temp = dest / (label + ".odom.partial.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(raw)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=("before", "after", "control", "helmert"))
    ap.add_argument("rings", nargs="?", type=int, choices=RINGS, default=8)
    args = ap.parse_args()
    assert (OUT / "predeclared_reading.md").read_text().strip() == READING
    if args.phase in ("before", "after"):
        inventory(args.phase)
    elif args.phase == "control":
        assert (OUT / "pre_pgo_diagnosis.json").exists()
        s32_run.OUT = OUT
        s32_run.run("control", args.rings)
    else:
        run_case(args.rings)
