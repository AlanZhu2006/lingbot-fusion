"""Stage physical OQ01 ring subsets before the FAST-LIO transport constructs PointCloud2."""
import csv
import hashlib
import json
import shutil
import struct
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/token-field-gate1b-001"
SOURCE = ROOT / "runs/long-oxford/input"
RINGS = {"ring64": 1, "ring16": 4, "ring08": 8}
HEADER = struct.Struct("<dI")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def held_returns(name, scan_id):
    """Return omitted physical ring IDs and absolute timestamps in source order."""
    step = RINGS[name]
    counts = np.loadtxt(SOURCE / "scan_index.txt", usecols=2, dtype=np.int64)
    if not 0 <= scan_id < len(counts):
        raise IndexError(scan_id)
    with (SOURCE / "spins.bin").open("rb") as stream:
        stream.seek(scan_id * HEADER.size + int(counts[:scan_id].sum()) * 24)
        start, n = HEADER.unpack(stream.read(HEADER.size))
        assert n == counts[scan_id]
        pts = np.frombuffer(stream.read(n * 24), "<f4").reshape(n, 6)
    physical = pts[:, 5].astype(np.uint16)
    omitted = physical % step != 0
    return physical[omitted], start + pts[omitted, 4].astype(np.float64)


def stage(dst):
    index = np.loadtxt(SOURCE / "scan_index.txt")
    config = yaml.safe_load((SOURCE / "fast.yaml").read_text())
    assert config["point_filter_num"] == 3 and not config["feature_extract_enable"]
    assert config["preprocess"]["lidar_type"] == 2 and config["preprocess"]["scan_line"] == 64
    cfg_hashes = {p: sha(SOURCE / p) for p in ("fast.yaml", "imu.txt", "scan_index.txt", "spins.bin")}
    counts = np.zeros(64, dtype=np.int64)
    budget = {}
    with ExitStack() as stack:
        stream = stack.enter_context((SOURCE / "spins.bin").open("rb"))
        outputs, audits, indices = {}, {}, {}
        for name, step in RINGS.items():
            sub = dst / name
            sub.mkdir()
            shutil.copyfile(SOURCE / "imu.txt", sub / "imu.txt")
            if step == 1:
                for p in ("fast.yaml", "scan_index.txt"):
                    shutil.copyfile(SOURCE / p, sub / p)
            else:
                cfg = yaml.safe_load((SOURCE / "fast.yaml").read_text())
                cfg["preprocess"]["scan_line"] = 64 // step
                cfg["point_filter_num"] = 1
                (sub / "fast.yaml").write_text(yaml.safe_dump(cfg))
                indices[name] = stack.enter_context((sub / "scan_index.txt").open("w"))
            outputs[name] = stack.enter_context((sub / "spins.bin").open("wb"))
            audits[name] = csv.writer(stack.enter_context((sub / "scan_audit.csv").open("w")))
            audits[name].writerow(("id", "header_s", "raw_points", "kept_points", "held_points",
                                   "first_kept_offset_s", "last_kept_offset_s", "first_held_offset_s",
                                   "last_held_offset_s", "deskew_points_expected"))
            budget[name] = []
        for i, (start, end, count, maxring) in enumerate(index):
            header = stream.read(HEADER.size)
            t, n = HEADER.unpack(header)
            assert t == start and n == count
            raw = stream.read(n * 24)
            x = np.frombuffer(raw, "<f4").reshape(n, 6)
            offsets = x[:, 4]
            ring = x[:, 5].astype(np.int32)
            assert np.array_equal(ring, x[:, 5]) and ring.min() >= 0 and ring.max() == maxring < 64
            assert offsets[-1] > 0 and np.all(np.diff(offsets) >= 0) and t + float(offsets[-1]) == end
            counts += np.bincount(ring, minlength=64)
            for name, step in RINGS.items():
                mask = ring % step == 0
                pts = x if step == 1 else x[mask]
                excluded = offsets[~mask]
                if step == 1:
                    outputs[name].write(header)
                    outputs[name].write(raw)
                else:
                    pts[:, 5] /= step
                    outputs[name].write(HEADER.pack(t, len(pts)))
                    outputs[name].write(pts.tobytes())
                    indices[name].write(f"{t:.9f} {t+float(pts[-1,4]):.9f} {len(pts)} {int(pts[:,5].max())}\n")
                assert pts[-1, 4] > 0
                xyz = pts[::3 if step == 1 else 1, :3]
                passed = int((np.sum(xyz * xyz, axis=1).astype(np.float64) > config["preprocess"]["blind"]**2).sum())
                budget[name].append(passed * 16)
                audits[name].writerow((i, repr(t), n, len(pts), len(excluded),
                                      float(pts[0, 4]), float(pts[-1, 4]),
                                      float(excluded[0]) if len(excluded) else "",
                                      float(excluded[-1]) if len(excluded) else "", passed))
        assert not stream.read(1) and np.all(counts > 0)
    # Exact baseline emitted IDs, before selecting strides. Prefer all sparse deskews.
    ids = np.loadtxt(ROOT / "runs/long-oxford/rate10/fast/poses.txt", usecols=-1, dtype=int)
    strides = dict(ring64=5, ring16=1, ring08=1)
    def sizes():
        return {k: int(np.array(v)[ids[::strides[k]]].sum()) for k, v in budget.items()}
    if sizes()["ring16"] + sizes()["ring08"] >= 1_000_000_000:
        strides["ring16"] = 2
    while sum(sizes().values()) > 1_000_000_000:
        strides["ring64"] += 1
    meta = dict(source_sha256=cfg_hashes, scans=len(index), raw_points_per_physical_ring=counts.tolist(),
                timestamp_convention="Absolute point time = original binary64 spin header + original binary32 offset in seconds. For each omitted point in the original spins.bin use physical_ring % step != 0. Kept order and offsets unchanged.",
                preprocess="Positive final point offsets throughout. Type 2 Velodyne, feature extraction disabled: keeps input index % point_filter_num == 0 then squared range > blind^2. Feature path rejects layer >= N_SCANS; missing-time fallback indexes yaw arrays by layer.",
                streams={}, expected_deskew_bytes=sizes(), export_strides=strides)
    for name, step in RINGS.items():
        hashes = {f: sha(dst / name / f) for f in cfg_hashes}
        if step == 1:
            assert hashes == cfg_hashes
        kept = int(counts[::step].sum())
        meta["streams"][name] = dict(physical_rings=list(range(0, 64, step)), stored_id="physical_id // step",
                                     step=step, kept_points=kept, held_points=int(counts.sum()) - kept,
                                     sha256=hashes, point_filter_num=3 if step == 1 else 1)
    (dst / "staging.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RUN) as tmp:
        dst = Path(tmp) / "inputs"
        dst.mkdir()
        stage(dst)
        dst.rename(RUN / "inputs")
