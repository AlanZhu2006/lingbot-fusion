"""Evaluate precomputed A-to-C relative camera poses against Oxford's TLS reference."""

import json
import sys
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from long_sequence.poses import interpolate, matrices  # noqa: E402


def hom(extr, scale):
    pose = np.eye(4)
    pose[:3] = extr
    pose[:3, 3] *= scale
    return pose


def error(relative, target):
    diff = np.linalg.inv(target) @ relative
    return {
        "trans_m": float(np.linalg.norm(diff[:3, 3])),
        "rot_deg": float(np.rad2deg(Rotation.from_matrix(diff[:3, :3]).magnitude())),
    }


def main():
    root = ROOT / "runs/long-oxford"
    ref = np.loadtxt(root / "raw/gt-tum.txt")
    ref = ref[np.argsort(ref[:, 0], kind="stable")]
    _, idx = np.unique(ref[:, 0], return_index=True)
    ref = ref[idx]
    stamp = ref[:, 0]
    # The same released body-to-lidar conversion used in long_sequence/score.py.
    bl = np.diag([-1.0, -1.0, 1.0, 1.0])
    bl[2, 3] = 0.124
    cl = np.array(
        yaml.safe_load((root / "raw/cam-lidar-imu.yaml").read_text())["cam0"][
            "T_cam_lidar"
        ]
    )
    world_lidar = matrices(ref) @ bl
    rows = []
    for event in sorted((root / "events").iterdir()):
        pred = np.load(ROOT / "runs/history-write/camera" / (event.name + ".npz"))
        ts = np.array(json.loads((event / "event.json").read_text())["times"])[[0, 5]]
        ix = np.searchsorted(stamp, ts).clip(1, len(stamp) - 1)
        if not (
            (ts >= stamp[0]) & (ts <= stamp[-1]) & (stamp[ix] - stamp[ix - 1] < 0.25)
        ).all():
            continue
        a, c = interpolate(stamp, world_lidar, ts) @ np.linalg.inv(cl)
        reference = np.linalg.inv(a) @ c
        s = float(pred["scale"])
        native = {
            k: np.linalg.inv(hom(pred["a"], s)) @ hom(pred[k], s)
            for k in ("frozen", "token")
        }
        rows.append(
            dict(
                event=event.name,
                frozen=error(native["frozen"], reference),
                token=error(native["token"], reference),
                change=error(native["token"], native["frozen"]),
            )
        )
    summary = {
        k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("trans_m", "rot_deg")}
        for k in ("frozen", "token", "change")
    }
    summary["wins"] = {
        m: sum(r["token"][m] < r["frozen"][m] for r in rows)
        for m in ("trans_m", "rot_deg")
    }
    dest = ROOT / "reports/history-write"
    dest.mkdir(exist_ok=True, parents=True)
    (dest / "camera.json").write_text(
        json.dumps(dict(summary=summary, events=rows), indent=2)
    )
    print(len(rows), summary)


if __name__ == "__main__":
    main()
