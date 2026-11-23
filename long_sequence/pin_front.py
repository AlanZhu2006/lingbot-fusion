"""Run the full PIN-SLAM pipeline on real deskewed scans with optional FAST-LIO relative-motion initialization."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import yaml

from poses import matrices
from feedback import Feedback

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "third_party/PIN_SLAM"))
import pin_slam  # noqa: E402
from dataset.slam_dataset import SLAMDataset  # noqa: E402
from utils.pgo import PoseGraphManager  # noqa: E402
from model.neural_points import NeuralPoints  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("--uniform", action="store_true")
p.add_argument(
    "--feedback",
    choices=[
        "shared",
        "token",
        "cell8",
        "explicit",
        "selective",
        "repeat",
        "head",
        "frozen",
        "shared8",
    ],
)
p.add_argument("--variant", choices=["full", "sparse"], default="full")
p.add_argument("--seed", type=int, default=42)
p.add_argument(
    "--branch-at-loop",
    action="store_true",
    help="Fork identical CPU tracking states for paired visual constraints",
)
a = p.parse_args()
root = a.root.resolve()
name = "pin-uniform" if a.uniform else "pin-fast"
if a.feedback:
    name = f"closed-{a.variant}-{a.feedback}"
if a.seed != 42:
    name += f"-seed{a.seed}"
if a.branch_at_loop:
    assert a.feedback == "repeat" and a.seed == 42
    name = "common-state"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
out = root / name
out.mkdir(exist_ok=True)
raw = np.loadtxt(root / "fast/poses.txt")
scans = sorted((root / "fast/deskew").glob("*.bin"))
idx = {int(r[-1]): i for i, r in enumerate(raw)}
ids = np.array([idx[int(s.stem)] for s in scans])
est = matrices(raw[ids])
times = raw[ids, 0]
cfg = yaml.safe_load(
    (base / "third_party/PIN_SLAM/config/lidar_slam/run_ncd_128.yaml").read_text()
)
cfg["setting"].update(
    name=name.replace("-", "_"),
    pc_path=str(root / "fast/deskew"),
    pose_path="",
    deskew=False,
    output_root=str(out),
)
cfg["continual"]["pool_capacity"] = 1000000
cfg["optimizer"].update(iters=10, batch_size=4096)
cfg["pgo"]["pgo_freq_frame"] = 20
(out / "config.yaml").write_text(yaml.safe_dump(cfg))

# Snapshot the live map one node before the first scan allowed to update visual memory.
requests = {}
maps = []
if not a.uniform and not a.feedback:
    (out / "anchors").mkdir(exist_ok=True)
    for record in sorted((root / "events").glob("*/event.json")):
        node = json.loads(record.read_text())["nodes"][3] - 1
        assert node >= 0
        requests.setdefault(node, []).append(record.parent.name)
    original_map = NeuralPoints.__init__

    def attach_map(self, config):
        original_map(self, config)
        maps.append(self)

    NeuralPoints.__init__ = attach_map

prep = SLAMDataset.preprocess_frame
on = []


def initialize(self):
    i = self.processed_frame
    assert not self.gt_pose_provided and self.pc_filenames[i] == scans[i].name
    if i:
        on.append(self.last_pose_ref.copy())
        if i - 1 in requests:
            points = maps[0].local_neural_points.detach().cpu().numpy()
            T = est[i - 1] @ np.linalg.inv(self.last_pose_ref)
            points = points @ T[:3, :3].T + T[:3, 3]
            keep = np.linalg.norm(points - est[i - 1, :3, 3], axis=1) < 45
            for label in requests[i - 1]:
                np.savez_compressed(
                    out / "anchors" / (label + ".npz"),
                    AB=points[keep].astype("f4"),
                    node=i - 1,
                    time=times[i - 1],
                )

    ok = prep(self)
    if ok and i and not a.uniform:
        prior = self.last_pose_ref @ np.linalg.inv(est[i - 1]) @ est[i]
        self.cur_pose_guess_torch = torch.as_tensor(
            prior, dtype=torch.float64, device=self.device
        )
    return ok


SLAMDataset.preprocess_frame = initialize

graph = []
original = PoseGraphManager.__init__


def start(self, config):
    original(self, config)
    assert not config.pgo_with_pose_prior and not config.use_reg_cov_mat
    graph.append(self)


PoseGraphManager.__init__ = start
write = SLAMDataset.write_results


def export(self):
    n = self.processed_frame
    assert n == len(est)
    pg = graph[0]
    self.poses_ts = times
    np.savez_compressed(
        (adapter.output if a.branch_at_loop else out) / "trajectory.npz",
        time=times,
        lio=est,
        odom=self.odom_poses[:n],
        pgo=self.pgo_poses[:n],
        causal=np.stack(on + [self.cur_pose_ref.copy()]),
        loops=np.asarray(pg.loop_edges, dtype=int).reshape(-1, 2),
        loop_trans=np.asarray(pg.loop_trans).reshape(-1, 4, 4),
        sigmas=pg.const_cov,
    )
    if not a.branch_at_loop:
        return write(self)


SLAMDataset.write_results = export
sys.argv = [str(base / "third_party/PIN_SLAM/pin_slam.py"), str(out / "config.yaml")]
sys.argv.extend(["--seed", str(a.seed)])
if a.feedback:
    if a.branch_at_loop:
        sys.path.insert(0, str(base / "late_loop"))
        from common_state import CommonState

        adapter = CommonState(root, times, est, out)
    else:
        adapter = Feedback(root, a.feedback, a.variant, times, est)
    source_path = Path(pin_slam.__file__)
    code = source_path.read_text()
    marker = "        T4 = get_time()"
    assert code.count(marker) == 1
    code = code.replace(
        marker,
        "        apply_visual(frame_id, pgm, dataset, neural_points, mapper, config)\n"
        + marker,
    )
    if a.branch_at_loop:
        end = "    pose_eval_results = dataset.write_results()"
        assert code.count(end) == 1
        code = code.replace(end, end + "\n    return")
    namespace = dict(
        __name__="pin_slam_feedback",
        __file__=str(source_path),
        apply_visual=adapter.apply,
    )
    exec(compile(code, str(source_path), "exec"), namespace)
    namespace["app"](standalone_mode=False)
    if a.branch_at_loop:
        adapter.finish()
    else:
        (out / "deliveries.json").write_text(json.dumps(adapter.log, indent=2))
else:
    pin_slam.app()
