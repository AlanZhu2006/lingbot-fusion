"""Thin only the slow mapper's support, holding raw FAST-LIO and PIN and all images fixed."""

import json
import sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1])
for source in sorted((root / "events").iterdir()):
    dest = root / "sparse" / "events" / source.name
    dest.mkdir(parents=True, exist_ok=True)
    with np.load(source / "observations.npz") as obs:
        arrays = {k: obs[k] for k in obs}
    for role in (0, 1, 3, 4):
        key = f"scan_{role}"
        scan = arrays[key]
        rng = np.random.default_rng(
            8053 + json.loads((source / "event.json").read_text())["role_ids"][role]
        )
        arrays[key] = scan[
            np.sort(rng.choice(len(scan), max(1, len(scan) // 8), replace=False))
        ]
    np.savez_compressed(dest / "observations.npz", **arrays)
    (dest / "event.json").write_text((source / "event.json").read_text())
