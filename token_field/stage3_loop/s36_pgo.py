"""S3-6 dev PGO replay. Use existing S3-2 and OQ02 P2 graph solvers."""
import json
import sys
from pathlib import Path
import numpy as np
from s36_replay import OUT, MANIFEST, check_manifest
from s36_verifier import accepted
from dev_common import save, guard
from token_field.oq02 import loops
from token_field.oq02.local import freeze_npz
from token_field.stage3_loop.s32_pgo import solve, invT
from token_field.stage3_loop.verify_inputs import OQ02, S32, candidates, d2_path


def compare_queries(original, revised):
    """Every candidate attribute, including the transform and covariance, must match."""
    for a, b in zip(original, revised, strict=True):
        old, new = a["winner"], b["winner"]
        assert dict(b, winner=dict(new, accepted=old["accepted"])) == a


def current_session(ring, rows, evidence):
    dest = OUT / "oq02"
    dest.mkdir(exist_ok=True)
    original_path = OQ02 / f"p2/{ring}r.queries.json"
    original = json.loads(original_path.read_text())
    updated = json.loads(original_path.read_text())
    by_query = {e["query"]: e for e in rows if e["query_session"] == "oq02"}
    selected = []
    for q in updated:
        winner = q["winner"]
        edge = by_query[q["query"]]
        assert (winner["route"], winner["old"]) == (edge["old_session"], edge["old"])
        winner["accepted"] = accepted(evidence[edge["id"]])
        if winner["accepted"]:
            selected.append(q["query"])
    compare_queries(original, updated)
    save(dest / f"{ring}r.queries.json", updated)
    loops.DEST = dest
    assert not (dest / f"{ring}r.npz").exists()
    assert not (dest / f"{ring}r.graph.json").exists()
    guard()
    solver = loops.solve
    def guarded_solve(*args):
        guard()
        return solver(*args)
    loops.solve = guarded_solve
    try:
        loops.correct(ring)
    finally:
        loops.solve = solver
    graph = json.loads((dest / f"{ring}r.graph.json").read_text())
    assert [rec["query"] for rec in graph] == selected
    assert [rec["edges"] for rec in graph] == list(range(1, len(selected) + 1))
    assert all(rec["gn"]["final"] <= rec["gn"]["initial"] for rec in graph)
    if not selected:
        with np.load(dest / f"{ring}r.npz") as new, np.load(d2_path("oq02", ring)) as base:
            for name in ("live", "map", "t"):
                np.testing.assert_array_equal(new[name], base[name])


def prior_session(ring, edge, score):
    dest = OUT / "oq01"
    dest.mkdir(exist_ok=True)
    label = f"oq01_A1_{ring}r"
    use = accepted(score)
    old, query = edge["old"], edge["query"]
    with np.load(d2_path("oq01", ring)) as base:
        t, live, mapped, chart = (base[k] for k in ("t", "live", "map", "camera0_from_initial_chart"))
    graph = dict(study="dev", id=edge["id"], old=old, query=query, verifier_defined=score is not None,
                 dev_log_bf=score, accepted=use, insertions=int(use))
    if use:
        measurement = json.loads((S32 / f"{label}.graph.json").read_text())
        with np.load(S32 / f"{label}.odom.npz") as odom:
            native, z, cov = (odom[k] for k in ("native_live", "Z", "cov"))
        np.testing.assert_array_equal(chart @ native, live)
        np.testing.assert_array_equal(measurement["loop_pose"], edge["T"])
        z = np.concatenate([z[:query], np.asarray(edge["T"])[None]])
        cov = np.concatenate([cov[:query], np.asarray(measurement["loop_cov_right"])[None]])
        optimized, info = solve(native[:query + 1], z, cov, old)
        anchor = optimized[-1] @ invT(native[query])
        mapped = chart @ np.concatenate([optimized, anchor @ native[query + 1:]])
        live[query:] = chart @ (anchor @ native[query:])
        graph.update(gn=info, anchor=anchor.tolist())
        with np.load(S32 / f"{label}.boundary.npz") as ref:
            np.testing.assert_array_equal(optimized, ref["optimized_history"])
            np.testing.assert_array_equal(anchor, ref["Q"])
        with np.load(S32 / f"{label}.npz") as ref:
            for pred, key in ((mapped, "map"), (live, "live")):
                np.testing.assert_allclose(pred, ref[key], rtol=0, atol=2e-12)
    file = dest / f"{ring}r.npz"
    assert not file.exists()
    guard()
    freeze_npz(file, t=t, live=live, map=mapped)
    save(dest / f"{ring}r.graph.json", graph)


def run(ring):
    guard()
    check_manifest(MANIFEST)
    rows = candidates(ring)
    if ring:
        check_manifest(OUT / "dev_verifier_predictions.sha256")
        records = [s for session in ("oq01", "oq02") for s in
                   json.loads((OUT / f"dev_point_{session}_{ring}r.json").read_text())["scores"]]
        assert all(x["accepted"] == accepted(x["total_log_bf"]) for x in records)
        evidence = {s["id"]: s["total_log_bf"] for s in records}
    else:
        evidence = {e["id"]: None for e in rows}
    assert set(evidence) == {e["id"] for e in rows}
    current_session(ring, rows, evidence)
    edge, = [e for e in rows if e["query_session"] == "oq01"]
    prior_session(ring, edge, evidence[edge["id"]])
    print("dev PGO complete for both sessions", ring, flush=True)


if __name__ == "__main__":
    run(int(sys.argv[1]))
