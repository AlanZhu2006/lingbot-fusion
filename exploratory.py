"""Post-pilot hypothesis: distinguish a shared scale, a learned shared correction, and partial pooling."""

import argparse
import json
from pathlib import Path

import torch

from train import build_reader, evaluate, read_data


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fits", type=Path)
    p.add_argument("pilot", type=Path)
    p.add_argument("estimated", type=Path)
    p.add_argument("oxford", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    full = {}
    for prefix, root, pack in (
        ("reference", a.pilot, "prepared_native"),
        ("estimated", a.estimated, "prepared_native"),
        ("physical", a.oxford, "prepared_full"),
    ):
        groups = read_data(root / pack)
        cases = [
            e
            for split, episodes in groups.items()
            if split != "train"
            for e in episodes
        ]
        output = {}
        for arm in ("global-scale", "shared", "hierarchical", "lidar", "explicit"):
            train_arm = arm if arm != "explicit" else "lidar"
            base = a.fits if arm in ("global-scale", "hierarchical") else a.pilot
            model = build_reader(train_arm)
            model.load_state_dict(
                torch.load(base / ("fit-" + train_arm) / "reader.pt", weights_only=True)
            )
            model.eval()
            output[arm] = evaluate(model, cases, [arm])
        full[prefix] = output
    (a.fits / "transfer.json").write_text(json.dumps(full, indent=2, allow_nan=False))
