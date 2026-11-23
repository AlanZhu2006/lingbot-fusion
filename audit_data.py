"""Independently verify on-disk calibration, event roles, partitions and beam/reference agreement."""

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    scenes = {}
    events = []
    for directory in sorted(a.events.iterdir()):
        meta = json.loads((directory / "event.json").read_text())
        old = scenes.setdefault(meta["scene"], meta["split"])
        assert old == meta["split"]
        obs = np.load(directory / "observations.npz")
        ref = np.load(directory / "reference.npz")
        D = ref["depth"].astype("f4")
        K = obs["K"]
        T = obs["poses"]
        assert meta["roles"] == ["A0", "A1", "away", "B0", "B1", "C", "D"]
        assert np.allclose(np.linalg.det(T[:, :3, :3]), 1.0, atol=1e-5)
        assert np.allclose(T[:, 3], [0, 0, 0, 1])
        assert np.linalg.norm(T[5, :3, 3] - T[4, :3, 3]) > 0.01
        errors = []
        for i, depth in enumerate(D):
            cloud = obs["scan_" + str(i)]
            z = cloud[:, 2]
            h, w = depth.shape
            uv = (cloud @ K.T)[:, :2] / np.maximum(z[:, None], 0.01)
            pix = np.rint(uv).astype(int)
            valid = (
                (z > 0.25)
                & (pix[:, 0] >= 0)
                & (pix[:, 0] < w)
                & (pix[:, 1] >= 0)
                & (pix[:, 1] < h)
            )
            x, y = pix[valid].T
            target = depth[y, x]
            good = (target > 0.25) & (target < 12)
            errors.extend(np.abs(z[valid][good] - target[good]))
        q = np.quantile(errors, [0.5, 0.9, 0.95]).tolist()
        if q[0] > 0.08:
            raise ValueError(f"depth projection sanity failed {directory} {q}")
        events.append(
            dict(
                event=directory.name,
                scene=meta["scene"],
                split=old,
                beam_pixel_error_m=q,
                comparison_samples=len(errors),
                away_displacement_m=float(np.linalg.norm(T[2, :3, 3] - T[0, :3, 3])),
            )
        )
    a.output.write_text(json.dumps(dict(scene_split=scenes, events=events), indent=2))
    print(
        len(events),
        "events",
        len(scenes),
        "buildings",
        np.median([e["beam_pixel_error_m"][0] for e in events]),
    )


if __name__ == "__main__":
    main()
