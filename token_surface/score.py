"""Validate sealed causal map reads, then score exported trajectories against Oxford TLS."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "late_loop"), str(ROOT / "long_sequence"), str(ROOT)]
from evaluate import Reference  # noqa: E402
from poses import interpolate, matrices  # noqa: E402
from trajectory_metrics import trajectory_metrics  # noqa: E402


def check(out):
    receipt = json.loads((out / "receipt.json").read_text())
    assert receipt["old_latent_redecoded"]
    rows = [json.loads(s) for s in (out / "frames.jsonl").read_text().splitlines()]
    assert [r["frame"] for r in rows] == list(range(2, receipt["frames"]))
    arms = rows[0]["read"].keys()
    versions = {k: {} for k in ("frozen", "shared8", "local8")}
    revised_uses = {k: 0 for k in versions}
    for row in rows:
        i = row["frame"]
        for k in arms:
            base = k if k in ("local8", "shared8") else "frozen"
            known = versions[base]
            read = row["read"][k]
            assert read["references"] == sorted(known)[-3:]
            assert all(j < i and known[j][0] < i for j in read["references"])
            if k in ("joint", "shared8", "local8"):
                revised_uses[base] += sum(known[j][0] > j for j in read["references"])
            if read["accepted"]:
                assert (
                    read["reason"] == "accepted"
                    and sum(read["train"])
                    and sum(read["hold"])
                )
        for base, entry in row.get("revisions", {}).items():
            assert entry["frame"] < i and (out / "maps" / entry["file"]).is_file()
            versions[base][entry["frame"]] = (i, entry["file"])
        for base, entry in row["maps"].items():
            assert (out / "maps" / entry["file"]).is_file() and entry["supported"] >= 0
            versions[base][i] = (i, entry["file"])
    with np.load(out / "tracks.npz") as track:
        for k in ["fast", *arms]:
            p = track[k]
            assert p.shape == (receipt["frames"], 4, 4) and np.isfinite(p).all()
            assert np.allclose(np.linalg.det(p[:, :3, :3]), 1, atol=1e-6)
            assert np.allclose(p[:, 3, :], [0, 0, 0, 1])
        assert np.allclose(track["time"][2:], [r["time"] for r in rows], atol=0, rtol=0)
    return rows, receipt, revised_uses


def score(out, dest):
    rows, receipt, uses = check(out)
    ref = Reference()
    track = np.load(out / "tracks.npz")
    t = track["time"]
    # Camera estimates become LiDAR body poses before scoring. PIN control uses its causal output.
    pins = np.load(ROOT / "runs/long-oxford/rate10/pin-fast/trajectory.npz")
    ar = {k: track[k] @ ref.cl[0] for k in track.files if k != "time"}
    assert (t >= pins["time"][0]).all() and (t <= pins["time"][-1]).all()
    ar["pin10_causal"] = interpolate(pins["time"], pins["causal"], t)
    subsets = {"overall": slice(receipt["first_scored"], None)}
    if len(t) > 65:
        subsets.update(first_pass=slice(3, 64), remainder=slice(64, None))
    result = dict(run=receipt, revised_reference_reads=uses, segments={})
    for name, sub in subsets.items():
        mask, truth, d = ref.args(t[sub])
        scores = {}
        for k, p in ar.items():
            scores[k] = trajectory_metrics(p[sub], mask, truth, d)
        result["segments"][name] = dict(
            scored=int(mask.sum()), distance_m=float(d[-1]), metrics=scores
        )
    accepted = {}
    for k in rows[0]["read"]:
        obs = [r["read"][k] for r in rows if r["frame"] >= receipt["first_scored"]]
        accepted[k] = dict(
            total=len(obs),
            accepted=sum(v["accepted"] for v in obs),
            coverage=sum(v["reason"] == "coverage" for v in obs),
            validation=sum(v["reason"] == "validation" for v in obs),
        )
    result["registration"] = accepted
    # Replay the map<-odom interface on real 10 Hz FAST-LIO2 timestamps. At a keyframe,
    # the correction uses the published pose at that same timestamp, never a future keyframe.
    front = np.loadtxt(ROOT / "runs/long-oxford/fast/poses.txt")
    start = receipt["first_scored"]
    use = (front[:, 0] >= t[start]) & (front[:, 0] <= t[-1])
    dense_t = front[use, 0]
    dense_fast = matrices(front[use])
    # Interpolation to the shutter needs the immediately following FAST-LIO2 report.
    release = front[np.searchsorted(front[:, 0], t), 0]
    latest = np.searchsorted(release, dense_t, side="right") - 1
    assert np.all(release[latest] <= dense_t)
    assert np.all(t[latest] <= dense_t)
    args = ref.args(dense_t)
    corrections = {}
    for arm in ("fast", *rows[0]["read"]):
        correction = ar[arm] @ np.linalg.inv(ar["fast"])
        corrections[arm] = correction[latest] @ dense_fast
    result["high_rate"] = dict(
        count=len(dense_t),
        interpolation_wait_seconds=dict(
            median=float(np.median(release - t)), maximum=float(np.max(release - t))
        ),
        scored=int(args[0].sum()),
        metrics={k: trajectory_metrics(v, *args) for k, v in corrections.items()},
    )
    result["writes"] = {}
    for k in ("shared8", "local8"):
        obs = [r["writes"][k] for r in rows if k in r["writes"]]
        rev = [r for r in rows if "revisions" in r]
        result["writes"][k] = dict(
            opportunities=len(obs),
            chosen=sum(v["chosen"] > 0 for v in obs),
            different_anchor_depth=sum(
                r["revisions"][k]["depth_sha"] != r["revisions"]["frozen"]["depth_sha"]
                for r in rev
            ),
        )
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    np.savez_compressed(dest / "body-trajectories.npz", time=t, **ar)
    np.savez_compressed(
        dest / "published-10hz.npz", time=dense_t, source_keyframe=latest, **corrections
    )
    print(
        json.dumps(
            {
                k: round(v["ate_m"], 4)
                for k, v in result["segments"]["overall"]["metrics"].items()
            }
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    score(a.run, a.dest)
