"""Finalize evidence when the declared control fails. Never starts a replay."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/stage1-diag2-20261128"
OLD = ROOT / "runs/stage1-diag-20261128/D2"
CASE = "oq01_A1_8r"
TREES = ("token_field/stage1_diag", "token_field/stage1_operator1",
         "runs/stage1-diag-20261128", "runs/stage1-operator1-cpu-v2")
RULES = """- D3: if no-vision live ATE is within 5% of D2 on 8r and 4r -> "vision has no net contribution inside Operator 1 at the current weighting". If no-vision is worse by >=5% -> vision contributes. Report per case.
- D4-a: if 64r live ATE drops below 0.20 m -> the dense gap is mainly a ray-budget artifact.
- D4-b: if 64r drops below 0.20 m -> grid resolution is a main factor.
- D5: if any |dt| reduces s_kin by >=5x vs dt=0 -> time sync is a major contributor (recommend online time-offset state, never a hard-coded offset)."""


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def integrity_check():
    after = {str(p.relative_to(ROOT)): digest(p) for tree in TREES
             for p in sorted((ROOT / tree).rglob("*")) if p.is_file()}
    before = {}
    for line in (OUT / "protected-before.sha256").read_text().splitlines():
        h, path = line.split("  ", 1)
        before[path] = h
    (OUT / "protected-after.sha256").write_text("".join(
        f"{after[p]}  {p}\n" for p in sorted(after)))
    result = dict(identical=before == after,
                  roots={tree: sum(p.startswith(tree + "/") for p in before) for tree in TREES},
                  before_files=len(before), after_files=len(after),
                  added=sorted(after.keys()-before.keys()), removed=sorted(before.keys()-after.keys()),
                  changed=sorted(p for p in before.keys() & after.keys() if before[p] != after[p]),
                  before_manifest_sha256=digest(OUT / "protected-before.sha256"),
                  after_manifest_sha256=digest(OUT / "protected-after.sha256"))
    write(OUT / "integrity.json", result)
    return result


def json_at(path):
    return json.loads(path.read_text())


def main():
    check = json_at(OUT / "control_check.json")
    assert not check["all_arrays_bitwise"]
    new = OUT / "control"
    old_row, new_row = [json_at(p / (CASE + ".json")) for p in (OLD, new)]
    refs, observed = [[json.loads(line) for line in (p / (CASE + ".windows.jsonl")).read_text().splitlines()]
                      for p in (OLD, new)]
    assert len(observed) == len(refs)
    first = next(i for i,(a,b) in enumerate(zip(refs, observed)) if a != b)
    assert first == 1
    mismatches = [k for k,v in check["arrays"].items() if not v["identical"]]
    with np.load(OLD / (CASE + ".npz")) as a, np.load(new / (CASE + ".npz")) as b:
        diffs = {k: float(np.abs(a[k]-b[k]).max()) for k in mismatches
                 if np.issubdtype(a[k].dtype, np.floating)}
    interval = {k: json_at(OUT / (k+"_numpy_interval.json")) for k in ("memnav","archive")}
    assert interval["memnav"]["kinetic_energy"] == observed[first]["energy"][0]
    assert interval["archive"]["kinetic_energy"] == refs[first]["energy"][0]
    scores = {}
    for key, row, log in (("D2 archive",old_row,refs),("Control",new_row,observed)):
        scores[key] = {s: {k: row[s][k] for k in ("rigid_ate_m","rpe10")} for s in ("live","map")}
        scores[key].update(scale=log[-1]["scale"], replay_s=row["elapsed_s"], wall_s=row.get("wall_s"))
    why = ("The memnav package entry point imported token_field before the campaign module ran. "
           "That package import had already loaded NumPy 1.26.0. The runner’s later search-path change "
           "could not replace the loaded module. Archived D2 used the lingbot-map numerical environment. "
           "With the same memnav executable, raw inputs and inertial-factor code, loading each NumPy build "
           "before token_field reproduces its corresponding event-1 energy exactly. The difference appears "
           "before visual or LiDAR registration factors enter the solve. This isolates a numerical-runtime "
           "difference at the first divergent edge. Full-trajectory equivalence under the archived build "
           "has not been tested.")
    status = {arm: "unevaluated after failed control" for arm in ("D3","D4-a","D4-b","D5","D6")}
    integrity = integrity_check()
    report = dict(status="stopped_at_control", case=CASE, control=check,
                  failed_arrays=mismatches, max_abs_element_delta=diffs, comparison=scores,
                  first_different_window=dict(index=first, reference=refs[first], observed=observed[first]),
                  first_interval_arithmetic=interval, cause=why, arms=status,
                  predeclared_interpretation=RULES, intervention_replays=0, integrity=integrity)
    write(OUT / "diag2_report.json", report)
    table = []
    for key,x in scores.items():
        metrics = [f'{x[s]["rigid_ate_m"]:.6f} / {x[s]["rpe10"]["m"]:.6f}' for s in ("live","map")]
        scales = " / ".join(f"{y:.6g}" for y in x["scale"])
        wall = "—" if x["wall_s"] is None else f'{x["wall_s"]:.2f}'
        table.append(f'| {key} | {" | ".join(metrics)} | {scales} | {x["replay_s"]:.2f} | {wall} |')
    count = len(check["arrays"])
    summary = f"""# Stage 1 Operator 1 diagnostic campaign

**Stopped at the D2 reproduction control on {CASE}.** {len(mismatches)} of {count} serialized arrays differed. Both archives have the same keys. No D3, D4 or D5 case was launched. The requested stop also precedes the D5 and D6 archive analyses.

| Run | Live ATE / RPE10 (m) | Map ATE / RPE10 (m) | Final variance ratios, kin / bias / LiDAR / vis | Replay (s) | Replay + scoring and output (s) |
| --- | ---: | ---: | --- | ---: | ---: |
{chr(10).join(table)}

Both rows cover all {new_row["spins"]:,} spins and {new_row["exposures"]} exposures. ATE uses rigid alignment. Translational RPE10 uses the first 10 m crossing. The archived run reports only replay wall time.

**Array comparison.** The differing arrays are {", ".join(chr(96)+k+chr(96) for k in mismatches)}. Bytewise equality includes keys, shape, dtype and C-order payload. The control check records a SHA-256 digest of every array on each side.

**First difference.** At event 1, about 0.100 s after the first knot, the kinetic energy is {observed[first]["energy"][0]:.17g} in the control and {refs[first]["energy"][0]:.17g} in D2. Both scales are still one at this event. {why}

**Inputs and isolation.** Both frozen visual caches came from the readable Stage 0 results tarball and matched their archived SHA-256 digests. The estimator received only camera IDs and timestamps from the D2 clock arrays and the archived development-calibration constants. Evaluation poses and masks were used only by the final scorer. The replay used one CPU process with OMP, OpenBLAS and MKL set to one thread. The four protected trees contain {integrity['before_files']} files and their before/after comparison returned {integrity['identical']}.

## Pre-declared interpretation

{RULES}

**Branch outcome.** The control stop condition fired. All four scientific interpretation branches are unevaluated. The D6 Hilti attribution is also unevaluated.
"""
    (OUT / "diag2_summary.md").write_text(summary)
    paths = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "outputs.sha256")
    (OUT / "outputs.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(OUT)}\n" for p in paths))
    assert integrity["identical"]


if __name__ == "__main__":
    main()
