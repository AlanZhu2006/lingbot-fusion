"""Chronological processed RGB-D streams and reproducible per-clip sensor interventions."""

from dataclasses import dataclass, fields, replace
from pathlib import Path
import re

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .packet import SensorPacket, make_packet
from .sensors import (
    draw_lever_arm,
    GRAVITY,
    empty_motion,
    simulate_forster_imu_from_poses,
    simulate_sparse_lidar,
)

TG_VAL = {"OldTownSummer", "NordicHarbor", "Office"}
TG_TRAIN = {
    "House",
    "ConstructionSite",
    "Hospital",
    "ForestEnv",
    "GreatMarsh",
    "AbandonedFactory",
    "DesertGasStation",
    "WesternDesertTown",
}
VK_TRAIN = {"Scene01", "Scene02", "Scene06", "Scene18"}
LAYOUT = {
    "tartan": "processed_tartanground_population_001",
    "arkit": "processed_arkit_population_001",
    "vkitti": "materialized_cut3r_vkitti2_001/mast3r_data/processed_vkitti",
    "tum": "eval_data/tum-dynamics/tum",
}


def crop_resize(rgb, depth, K, size):
    """Centered cover-resize with OpenCV half-pixel sampling and integer-center intrinsics."""
    w, h = size
    ih, iw = rgb.shape[:2]
    if depth.shape != (ih, iw):
        raise ValueError("unregistered RGB-D")
    ratio = max(w / iw, h / ih)
    rw, rh = max(w, round(iw * ratio)), max(h, round(ih * ratio))
    dx, dy = (rw - w) // 2, (rh - h) // 2
    A = np.array(
        [
            [rw / iw, 0, (rw / iw - 1) / 2 - dx],
            [0, rh / ih, (rh / ih - 1) / 2 - dy],
            [0, 0, 1],
        ]
    )
    roi = np.s_[dy : dy + h, dx : dx + w]
    rgb = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_AREA)[roi]
    depth = cv2.resize(depth, (rw, rh), interpolation=cv2.INTER_NEAREST_EXACT)[roi]
    return rgb, depth, (A @ K).astype("f4")


def frame_number(name):
    match = re.search(r"(\d+)(?!.*\d)", name)
    if not match:
        raise ValueError(f"no chronological frame ID in {name}")
    return int(match.group())


@dataclass
class Sequence:
    domain: str
    scene: str
    root: Path
    names: list
    times: np.ndarray
    Ks: object = None
    poses: object = None
    depths: object = None

    def camera(self, i):
        if self.poses is not None:
            return self.Ks[i], self.poses[i]
        name = self.names[i]
        path = (
            self.root / "cameras" / (name + ".npz")
            if self.domain == "tartan"
            else self.root / (name + "_cam.npz")
        )
        with np.load(path) as data:
            return data["camera_intrinsics"], data["camera_pose"]

    def frame(self, i, size):
        name = self.names[i]
        if self.domain == "tartan":
            rgbpath = self.root / "images" / (name + ".jpg")
            depth = np.load(self.root / "depths" / (name + ".npy"))
            mask = np.load(self.root / "masks" / (name + ".npy")).astype(bool)
            depth = np.where(mask | (depth >= 1000), 0.0, depth)
        elif self.domain == "arkit":
            rgbpath = self.root / "vga_wide" / name.replace(".png", ".jpg")
            depth = read_depth(self.root / "lowres_depth" / name) / 1000.0
        elif self.domain == "vkitti":
            rgbpath = self.root / (name + "_rgb.jpg")
            depth = read_depth(self.root / (name + "_depth.png")) / 100.0
            depth[depth >= 655] = 0.0
        else:
            rgbpath = self.root / name
            depth = (
                read_depth(self.root / self.depths[i]) / 5000
                if self.depths[i]
                else None
            )
        img = cv2.imread(str(rgbpath))
        if img is None:
            raise FileNotFoundError(rgbpath)
        if depth is None:
            depth = np.zeros(img.shape[:2], "f4")
        depth = np.where(np.isfinite(depth) & (depth > 0), depth, 0.0).astype("f4")
        K, _ = self.camera(i)
        return crop_resize(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), depth, K, size)


def read_depth(path):
    value = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if value is None:
        raise FileNotFoundError(path)
    return value.astype("f4")


def discover(root, split, domains=("tartan", "arkit", "vkitti")):
    if split not in ("train", "val"):
        raise ValueError(split)
    root = Path(root)
    sequences = []
    for dom in domains:
        base = root / LAYOUT[dom]
        if not base.is_dir():
            raise FileNotFoundError(base)
        if dom == "tum":
            sequences.extend(tum_sequences(base))
        elif dom == "arkit":
            base = base / ("Training" if split == "train" else "Test")
            for f in sorted(base.glob("*/new_scene_metadata.npz")):
                with np.load(f) as m:
                    names = m["images"].astype(str)
                    t = np.asarray([float(Path(x).stem.split("_")[-1]) for x in names])
                    order = t.argsort()
                    poses = m["trajectories"][order]
                    values = m["intrinsics"][order]
                K = np.tile(np.eye(3), (len(order), 1, 1))
                K[:, 0, 0], K[:, 1, 1], K[:, 0, 2], K[:, 1, 2] = values[:, 2:].T
                for ids in np.split(
                    np.arange(len(t)), np.flatnonzero(np.diff(t[order]) > 1.0) + 1
                ):
                    sequences.append(
                        Sequence(
                            dom,
                            f.parent.name,
                            f.parent,
                            names[order][ids].tolist(),
                            t[order][ids],
                            K[ids],
                            poses[ids],
                        )
                    )
        else:
            dirs = (
                sorted(base.iterdir())
                if dom == "tartan"
                else sorted(base.glob("Scene*/*/Camera_[01]"))
            )
            for d in dirs:
                if dom == "tartan":
                    scene = d.name.split("__")[0]
                    if scene not in (TG_TRAIN if split == "train" else TG_VAL):
                        continue
                    names = [p.stem for p in (d / "images").glob("*.jpg")]
                else:
                    scene = d.parent.parent.name
                    if scene not in (VK_TRAIN if split == "train" else {"Scene20"}):
                        continue
                    names = [p.name[:-8] for p in d.glob("*_rgb.jpg")]
                names.sort(key=frame_number)
                ids = np.array([frame_number(k) for k in names])
                for group in np.split(
                    np.arange(len(ids)), np.flatnonzero(np.diff(ids) != 1) + 1
                ):
                    if len(group):
                        sequences.append(
                            Sequence(
                                dom,
                                scene,
                                d,
                                [names[i] for i in group],
                                ids[group] * 0.1,
                            )
                        )
        if not any(s.domain == dom for s in sequences):
            raise ValueError(f"no {dom} {split} streams in {base}")
    return sequences


def associate(times, other, tol):
    candidates = []
    for i, t in enumerate(times):
        lo, hi = np.searchsorted(other, [t - tol, t + tol])
        candidates.extend(
            (abs(other[j] - t), i, j) for j in range(lo, hi) if abs(other[j] - t) < tol
        )
    result, used = {}, set()
    for _, i, j in sorted(candidates):
        if i not in result and j not in used:
            result[i] = j
            used.add(j)
    return result


def tum_sequences(base):
    for d in sorted(base.glob("rgbd_dataset_freiburg3_*")):
        rgb, depth = (
            np.loadtxt(d / k, dtype=str, ndmin=2) for k in ("rgb.txt", "depth.txt")
        )
        gt = np.loadtxt(d / "groundtruth.txt")
        times = rgb[:, 0].astype(float)
        pose = associate(times, gt[:, 0], 0.02)
        ids = sorted(pose)
        dep = associate(times[ids], depth[:, 0].astype(float), 0.005)
        rows = gt[[pose[i] for i in ids]]
        poses = np.tile(np.eye(4), (len(ids), 1, 1))
        poses[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
        poses[:, :3, 3] = rows[:, 1:4]
        K = np.array([[535.4, 0, 320.1], [0, 539.2, 247.6], [0, 0, 1.0]])
        yield Sequence(
            "tum",
            d.name,
            d,
            rgb[ids, 1].tolist(),
            times[ids],
            np.broadcast_to(K, (len(ids), 3, 3)),
            poses,
            [depth[dep[j], 1] if j in dep else None for j in range(len(ids))],
        )


def prepare(seq, ids, size):
    ids = np.asarray(ids, dtype=int)
    if np.any(np.diff(ids) <= 0):
        raise ValueError("forward_only requires strictly increasing source IDs")
    rgb, depth, K = map(np.stack, zip(*(seq.frame(i, size) for i in ids)))
    native = np.stack([seq.camera(i)[1] for i in range(ids[0], ids[-1] + 1)])
    return dict(
        imgs=torch.from_numpy(rgb).permute(0, 3, 1, 2).float().div(255),
        depth=depth,
        K=K,
        native=native,
        times=seq.times[ids[0] : ids[-1] + 1],
        keys=ids - ids[0],
        domain=seq.domain,
    )


def observed(
    clip, rings, use_imu, has_K, burst, seed, gamma=1.0, noise=True, lever_arm=None
):
    lidar_seed, imu_seed = np.random.SeedSequence(seed).spawn(2)
    rng = np.random.default_rng(lidar_seed)
    rig = rng.uniform(-2, 2, 2)
    z = np.stack(
        [
            simulate_sparse_lidar(d * gamma, K, rings, rng, rig_angles=rig)
            for d, K in zip(clip["depth"], clip["K"])
        ]
    )
    n = len(z)
    valid = np.full(n, float(rings > 0), "f4")
    if burst is not None:
        valid[burst] = 0.0
        z[burst] = 0.0
    motion = empty_motion(n)
    if use_imu:
        motion = simulate_forster_imu_from_poses(
            clip["native"],
            clip["times"],
            GRAVITY[clip["domain"]],
            np.random.default_rng(imu_seed),
            keyframes=clip["keys"],
            add_noise=noise,
            scale_gamma=gamma,
            lever_arm=lever_arm
            if lever_arm is not None
            else draw_lever_arm(np.random.default_rng([seed, 8])),
        )
    return make_packet(
        clip["K"][None],
        np.full((1, n), has_K),
        z[None],
        valid[None],
        {k: v[None] for k, v in motion.items()},
    )


def twin_truth(gt, gamma):
    """Scale translations about the first camera origin in the original world axes."""
    poses = gt["poses"].clone()
    t = gt["poses"][..., :3, 3]
    poses[..., :3, 3] = t[:, :1] + gamma[:, None, None] * (t - t[:, :1])
    return {**gt, "poses": poses, "depth": gt["depth"] * gamma[:, None, None, None]}


def regime(index):
    """Eight-clip strata and a separate clock over LiDAR-bearing clips."""
    block, slot = divmod(index, 8)
    label = ("aligned", "outage", "imu_only")[min(2, max(0, (slot - 2) // 2))]
    imu = slot >= 6 or slot % 2 == 0
    lidar_index = block * 6 + slot
    twin = label != "imu_only" and lidar_index % 4 == (lidar_index // 4) % 4
    number = lidar_index // 4
    kind = ("fixed", "regenerated")[number % 2] if twin else "none"
    gamma = (0.5, 2.0, 2.0, 0.5)[number % 4] if twin else 1.0
    long_gap = slot == (0, 2, 4, 6, 7)[block % 5]
    return label, imu, long_gap, kind, gamma


def sample_ids(times, n, rng, long_gap):
    """Select exposures on the original clock. Retain all native poses between exposures."""
    # Search from a random start. Tail-short sequences can admit a shorter normal stride.
    last_start = len(times) - n
    start = int(rng.integers(last_start + 1))
    gap = int(rng.integers(1, n)) if long_gap else -1
    ids = [start]
    stride = int(rng.integers(3, 11))
    for j in range(1, n):
        prev = ids[-1]
        bound = len(times) - (n - j)
        if j == gap:
            lo = max(prev + 1, np.searchsorted(times, times[prev] + 1.1))
            hi = min(bound, np.searchsorted(times, times[prev] + 5.5, side="right") - 1)
            if lo > hi:
                return None
            end = int(rng.integers(lo, hi + 1))
        else:
            end = min(
                prev + stride,
                bound,
                np.searchsorted(times, times[prev] + 1.0, side="right") - 1,
            )
            if end <= prev:
                return None
        ids.append(end)
    return np.asarray(ids), gap


def fixed_twin(packet, gamma):
    return replace(
        packet,
        sparse_depth=packet.sparse_depth * gamma,
        u_ref=packet.u_ref + (packet.valid_frac > 0) * np.log(gamma),
    )


class MetricDataset(torch.utils.data.Dataset):
    """Index-addressed augmentations make prefetch and optimizer-boundary restart independent."""

    def __init__(
        self, root, *, clip_len=12, size=(504, 280), seed=1701, sequences=None
    ):
        self.sequences = discover(root, "train") if sequences is None else sequences
        self.groups = {
            d: [s for s in self.sequences if s.domain == d and len(s.names) >= clip_len]
            for d in GRAVITY
        }
        if not all(self.groups.values()):
            raise ValueError("missing eligible training domain")
        self.clip_len, self.size, self.seed = clip_len, size, seed

    def __len__(self):
        return 2**31 - 1

    def source(self, rng, long_gap=False):
        for attempt in range(512):
            seqs = self.groups[rng.choice(list(self.groups))]
            seq = seqs[rng.integers(len(seqs))]
            sample = sample_ids(seq.times, self.clip_len, rng, long_gap)
            if sample is not None:
                ids, gap = sample
                return prepare(seq, ids, self.size), gap
        raise ValueError("no timestamped training span for requested interval")

    def blank_stream(self, index):
        clip, _ = self.source(np.random.default_rng([self.seed, index, 48]))
        imgs = clip["imgs"][None]
        zero = torch.zeros(imgs.shape[:2])
        return imgs, make_packet(
            clip["K"][None], zero, torch.zeros_like(imgs[:, :, 0]), zero
        )

    def __getitem__(self, index):
        rng = np.random.default_rng([self.seed, index])
        label, imu, long_gap, kind, gamma = regime(index)
        n = self.clip_len
        rings = (
            int(rng.choice([4, 8, 16, 32, 64]))
            if label == "aligned"
            else (8 if label == "outage" else 0)
        )
        k = rng.random() < 0.85
        burst = None
        if label == "outage":
            begin = int(rng.integers(1, n - 5))
            burst = slice(begin, begin + 6)
        for attempt in range(128):
            clip, gap = self.source(rng, long_gap)
            seed = int(rng.integers(2**32))
            args = (clip, rings, imu, k, burst, seed)
            p = observed(*args)
            if (imu and not p.imu_valid.any()) or (rings and not p.valid_frac.any()):
                continue
            if long_gap and not p.imu_valid[0, gap]:
                continue
            if burst and not p.valid_frac[:, : burst.start].any():
                continue
            break
        else:
            raise ValueError("no valid physical training interval")
        twin = p
        if kind == "regenerated":
            twin = observed(*args, gamma)
        elif kind == "fixed":
            twin = fixed_twin(p, gamma)
        return dict(
            imgs=clip["imgs"],
            packet=p,
            twin=twin,
            gamma=gamma,
            regime=label,
            imu=imu,
            long_gap=long_gap,
            kind=kind,
            gt=dict(
                depth=torch.from_numpy(clip["depth"]),
                K=torch.from_numpy(clip["K"]),
                poses=torch.from_numpy(clip["native"][clip["keys"]]).float(),
                arkit=clip["domain"] == "arkit",
            ),
        )


def collate(samples):
    def packets(key):
        return SensorPacket(
            **{
                f.name: torch.cat([getattr(s[key], f.name) for s in samples], 0)
                for f in fields(SensorPacket)
            }
        )

    return dict(
        meta=[
            {k: s[k] for k in ("regime", "imu", "long_gap", "kind")} for s in samples
        ],
        imgs=torch.stack([s["imgs"] for s in samples]),
        packet=packets("packet"),
        twin=packets("twin"),
        gamma=torch.tensor([s["gamma"] for s in samples]),
        gt=torch.utils.data.default_collate([s["gt"] for s in samples]),
    )
