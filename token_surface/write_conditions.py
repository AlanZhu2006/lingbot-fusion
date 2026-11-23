"""Measure spatially varying depth error at B, before a frozen map sees any write."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from replay import K, load_model, restore
from registration import split
from prepare import front_samples
from validate_motion import committed_frames


def measure(source, out, follow):
    torch.set_num_threads(2)
    model = load_model()
    records = []
    for row in committed_frames(source, follow):
        if not row["writes"]:
            continue
        path = source / "maps" / row["maps"]["frozen"]["file"]
        surface, _ = restore(model, path)
        z = surface.xyz[:, :, 2]
        with np.load(path) as data:
            uv, depth = front_samples(data["scan"], K, z.shape)
        x, y = uv.T
        use = (depth > 0.8) & (depth < 25) & (z[y, x] > 0.2) & (~split(uv))
        x, y, d = x[use], y[use], depth[use]
        err = np.log(z[y, x] / d)
        tiles = 4 * (y // 84) + (x // 84)
        medians = [
            float(np.median(err[tiles == t]))
            for t in range(12)
            if np.sum(tiles == t) >= 6
        ]
        if len(medians) < 4:
            continue
        bias = float(np.median(medians))
        mad = float(np.median(abs(np.asarray(medians) - bias)))
        records.append(
            dict(
                frame=row["frame"],
                training_rays=len(err),
                covered_tiles=len(medians),
                global_log_bias=bias,
                spatial_mad_log=mad,
            )
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(records, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--follow", action="store_true")
    a = p.parse_args()
    measure(a.source, a.out, a.follow)
