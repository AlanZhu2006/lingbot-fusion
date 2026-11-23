"""Cross-check timestamps, map provenance, paired factors and archived outputs."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
base = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def matrices_ok(t):
    assert np.isfinite(t).all()
    r = t[:, :3, :3]
    assert np.max(abs(np.linalg.det(r) - 1)) < 1e-4
    assert np.max(abs(r.transpose(0, 2, 1) @ r - np.eye(3))) < 1e-4


s = json.loads((root / "scores.json").read_text())
front = np.loadtxt(root / "fast/poses.txt")
dense = np.loadtxt(root / "rate10/fast/poses.txt")
seed = np.load(root / "pin-fast/trajectory.npz")
assert (
    len(front) == len(dense)
    and np.array_equal(front[:, 0], dense[:, 0])
    and np.all(np.diff(front[:, 0]) > 0)
)
assert len(seed["time"]) == len(front[::5])
names = []
for variant, src in (("full", root), ("sparse", root / "sparse")):
    events = json.loads((src / "visual.json").read_text())
    names.append([e["name"] for e in events if e["accepted"]])
    for e in events:
        meta = json.loads((src / "events" / e["name"] / "event.json").read_text())
        snap = np.load(root / "pin-fast/anchors" / (e["name"] + ".npz"))
        assert (
            snap["node"] == e["nodes"][3] - 1
            and snap["time"] < seed["time"][e["nodes"][3]]
        )
        assert all(np.diff(meta["times"]) > 0) and min(meta["scan_age_s"]) >= 0
        assert set(e["factors"]) == {"explicit", "shared", "cell8", "token"}
        assert len(e["factors"]["token"]) == 4
    for file in (
        "graphs.npz",
        "dense_pin_graphs.npz",
        "single_switch.npz",
        "laser_lio_only.npz",
    ):
        with np.load(src / file) as z:
            for k in z:
                matrices_ok(z[k])
assert names[0] == names[1]
for key in s["closed_loop"]:
    folder = root / key
    z = np.load(folder / "trajectory.npz")
    d = json.loads((folder / "deliveries.json").read_text())
    matrices_ok(z["causal"])
    matrices_ok(z["pgo"])
    assert len(d) == (0 if "repeat" in key else len(names[0]))
    assert all(
        seed["time"][x["arrival"]]
        >= next(e["times"][5] for e in events if e["name"] == x["event"])
        for x in d
    )
assert len(s["closed_loop"]) == 13 and len(s["high_rate"]) >= 4
assert set(s["variants"]["full"]["dense_pin_graph"]) == set(
    s["variants"]["sparse"]["dense_pin_graph"]
)
archive = {
    "time_10hz": front[:, 0],
    "fast_lio_tum": front[:, :8],
    "time_2hz": seed["time"],
    "pin_2hz": seed["pgo"],
}
for method in ("pin-uniform", "pin-fast"):
    with np.load(root / "rate10" / method / "trajectory.npz") as z:
        archive["fullrate_" + method + "_final"] = z["pgo"]
for name in s["closed_loop"]:
    with np.load(root / name / "trajectory.npz") as z:
        archive[name + "_online"] = z["causal"]
        archive[name + "_final"] = z["pgo"]
np.savez_compressed(root / "estimated-trajectories.npz", **archive)
checksums = {
    str(f.relative_to(root)): sha(f)
    for f in [
        root / "scores.json",
        root / "estimated-trajectories.npz",
        root / "pin-fast/trajectory.npz",
        root / "rate10/pin-fast/trajectory.npz",
        root / "graphs.npz",
        root / "visual.json",
        root / "sparse/visual.json",
        root / "route.png",
    ]
}
receipt = dict(
    dataset=json.loads((base / "long_sequence/protocol.json").read_text())[
        "dataset_revision"
    ],
    source={
        p: subprocess.check_output(
            ["git", "-C", str(base / "third_party" / p), "rev-parse", "HEAD"], text=True
        ).strip()
        for p in ("FAST_LIO", "PIN_SLAM", "lingbot-map")
    },
    image=subprocess.check_output(
        ["docker", "image", "inspect", "ros:noetic-perception", "--format", "{{.Id}}"],
        text=True,
    ).strip(),
    raw=json.loads((root / "stage-v2.log").read_text()),
    checksums=checksums,
    paired_edges=len(names[0]),
    closed_loop_runs=len(s["closed_loop"]),
    full_rate_replay_max_position_difference_m=float(
        np.max(np.linalg.norm(front[:, 1:4] - dense[:, 1:4], axis=1))
    ),
    dense_reference_nodes=s["high_rate"]["nodes"],
    score_file="scores.json",
)
(root / "verification.json").write_text(json.dumps(receipt, indent=2))
print(
    "verified",
    len(names[0]),
    "paired visual factors,",
    len(s["closed_loop"]),
    "native feedback/control replays",
)
