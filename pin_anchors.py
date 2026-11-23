"""Build PIN-SLAM anchor snapshots from measured support frames with fixed poses."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party/PIN_SLAM"))
sys.path.append(str(ROOT / ".deps"))
from model.neural_points import NeuralPoints  # noqa: E402
from utils.config import Config  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    for event in sorted(a.events.iterdir()):
        out = a.output / (event.name + ".npz")
        if out.exists():
            continue
        obs = np.load(event / "observations.npz")
        cfg = Config()
        cfg.device = "cpu"
        cfg.silence = True
        cfg.setup_dtype()
        cfg.buffer_size = 200003
        cfg.voxel_size_m = 0.12
        net = NeuralPoints(cfg)
        dist = np.linalg.norm(np.diff(obs["poses"][:, :3, 3], axis=0), axis=1)
        net.travel_dist = torch.tensor(np.r_[0, dist.cumsum()], dtype=torch.float32)
        snapshots = {}
        for i in [0, 1, 3, 4]:
            t = torch.tensor(obs["poses"][i], dtype=torch.float32)
            scan = obs["scan_" + str(i)]
            if i in (3, 4):
                scan = scan[np.arange(len(scan)) % 5 != 0]
            points = torch.tensor(scan) @ t[:3, :3].T + t[:3, 3]
            net.update(points, t[:3, 3], t[:3, :3], i)
            if i in (1, 4):
                snapshots["A" if i == 1 else "AB"] = (
                    net.neural_points.detach().numpy().copy()
                )
        np.savez_compressed(out, **snapshots)
        print(event.name, len(snapshots["AB"]), flush=True)


if __name__ == "__main__":
    main()
