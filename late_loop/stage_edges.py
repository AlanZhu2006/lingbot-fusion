"""Export the exact same camera-frame factors to the PIN live and saved-graph interfaces."""

import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "runs/late-loop"
src = out / "pin-input"
src.mkdir(parents=True, exist_ok=True)
fast = ROOT / "runs/long-oxford/fast"
if not (src / "fast").exists():
    (src / "fast").symlink_to(fast, target_is_directory=True)
est = np.load(ROOT / "runs/long-oxford/pin-fast/trajectory.npz")
events = json.loads((out / "visits.json").read_text())["events"]
converted = []
for meta in events:
    d = out / "events" / meta["name"]
    edge = json.loads((d / "edge.json").read_text())
    obs = np.load(d / "input.npz")
    keep = [0, 1, 2, 3, 4, 6]
    times = np.asarray(edge["times"])[keep]
    nodes = np.searchsorted(est["time"], times, side="right") - 1
    assert nodes.min() >= 0 and np.max(times - est["time"][nodes]) < 0.6
    dest = src / "events" / edge["name"]
    dest.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest / "observations.npz", poses=obs["poses"][keep])
    converted.append(
        dict(
            name=edge["name"],
            accepted=edge["accepted"],
            nodes=nodes.tolist(),
            times=times.tolist(),
            factors=edge["factors"],
        )
    )
tmp = src / "visual.partial"
tmp.write_text(json.dumps(converted, indent=2))
tmp.replace(src / "visual.json")
print("delivered", sum(e["accepted"] for e in converted), "/", len(events))
