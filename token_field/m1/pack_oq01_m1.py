"""Rebuild the immutable M1 packet from the locked M0 packet and raw OQ01 sensors."""

import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import tarfile

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from .raster_codec import encode, decode
from .sensors import empty_motion, preintegrate_imu_segment

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/token-field-gate-m1"
M0 = ROOT / "runs/token-field-gate-m0/oq01_m0_data.tar"
RAW = ROOT / "runs/long-oxford/input"
M0_DIGEST = "d65d6f546d0b06c3fa6c34ea06ecaa8df441d90dcaf623d23c731d21851a2841"


def arrays(tar, name):
    with np.load(io.BytesIO(tar.extractfile(name).read()), allow_pickle=False) as f:
        return dict(f)


def add(tar, name, data):
    if isinstance(data, dict):
        stream = io.BytesIO()
        np.savez_compressed(stream, **data)
        data = stream.getvalue()
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def raster(raw, ids, extr, K, size):
    xyz = raw[ids, :3] @ extr[:3, :3].T + extr[:3, 3]
    keep = xyz[:, 2] > 0.5
    xyz, ids = xyz[keep], ids[keep]
    uv = np.rint((xyz @ K.T)[:, :2] / xyz[:, 2:]).astype(int)
    ok = ((uv >= 0) & (uv < size)).all(1)
    pix = uv[ok, 1] * size[0] + uv[ok, 0]
    z = xyz[ok, 2].astype("f4")
    order = np.argsort(z, kind="stable")
    idx, first = np.unique(pix[order], return_index=True)
    win = order[first]
    return idx.astype("i4"), z[win], ids[ok][win]


def pack():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized()
    assert hashlib.sha256(M0.read_bytes()).hexdigest() == M0_DIGEST
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / "oq01_m1_data.tar"
    tmp = dest.with_suffix(".tmp")
    scans = np.loadtxt(RAW / "scan_index.txt")
    offsets = np.r_[0, np.cumsum(12 + 24 * scans[:, 2].astype(int))]
    imu = np.loadtxt(RAW / "imu.txt")
    assert np.all(np.diff(imu[:, 0]) > 0)
    mapping = yaml.safe_load((RAW / "fast.yaml").read_text())["mapping"]
    R_IL = np.array(mapping["extrinsic_R"]).reshape(3, 3)
    with (
        tarfile.open(M0) as src,
        (RAW / "spins.bin").open("rb") as spins,
        tmp.open("wb") as stream,
        gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as gz,
        tarfile.open(fileobj=gz, mode="w|") as dst,
    ):
        m = json.load(src.extractfile("manifest.json"))
        for member in src:
            dst.addfile(member, src.extractfile(member))
        results = M0.parent / "results.tar"
        assert (
            hashlib.sha256(results.read_bytes()).hexdigest()
            == "02ca7f92088daf0f226517fe8b95eb1dd72245985defb16c05ff0f29cc73ceae"
        )
        with tarfile.open(results) as baseline:
            add(dst, "reference/windows.json", baseline.extractfile("./windows.json").read())
        frames = m["frames"]
        K, size = np.array(m["K"]), np.array(m["size"])

        def read(i):
            spins.seek(offsets[i])
            stamp, n = struct.unpack("<dI", spins.read(12))
            assert (stamp, n) == (scans[i, 0], scans[i, 2])
            return np.fromfile(spins, "<f4", n * 6).reshape(n, 6)

        withheld, window_names = {}, set()
        targets = frustum = 0
        for w in m["windows"]:
            window_names.update(w["frames"])
            i = frames[w["id"]]["scan"]
            raw = read(i)
            r = np.linalg.norm(raw[:, :3], axis=1)
            held = np.flatnonzero((raw[:, 5] % 4 != 0) & (r > 0.7) & (r < 30))
            score = arrays(src, "score/" + w["id"] + ".npz")
            ids = held[score["ids"]]
            np.testing.assert_array_equal(raw[ids, 5], score["ring"])
            np.testing.assert_array_equal(r[ids], score["reference"])
            withheld[i] = np.union1d(withheld.get(i, np.array([], int)), ids)
            if w["split"] == "evaluation":
                targets += len(ids)
                frustum += int(score["frustum"].sum())
        assert (targets, frustum) == (6656, 1104)
        for name, f in frames.items():
            i = f["scan"]
            extr = np.asarray(m["calibration"][name[:4]]["T_cam_lidar"])
            raw = read(i)
            assert scans[i, 1] == f["scan_end"] <= f["timestamp"]
            assert scans[i, 0] + raw[:, 4].astype(float).max() <= f["timestamp"]
            r = np.linalg.norm(raw[:, :3], axis=1)
            valid = (r > 0.7) & (r < 30)
            banned = withheld.get(i, np.array([], int))
            obs = arrays(src, "obs/" + name + ".npz")
            extra = {}
            for count, key in [
                (4, "4"),
                (8, "8"),
                (16, "16"),
                (32, "32_wh"),
                (64, "64_wh"),
                (64, "64"),
            ]:
                if (
                    key == "64"
                    and name[:4] != "cam0"
                    or key.endswith("_wh")
                    and name not in window_names
                ):
                    continue
                ids = np.flatnonzero(valid & (raw[:, 5] % (64 // count) == 0))
                if key.endswith("_wh"):
                    ids = np.setdiff1d(ids, banned, assume_unique=True)
                idx, z, winners = raster(raw, ids, extr, K, size)
                if key != "64":
                    assert (
                        np.intersect1d(ids, banned).size
                        == np.intersect1d(winners, banned).size
                        == 0
                    )
                if key in ("8", "16"):
                    np.testing.assert_array_equal(idx, obs["idx" + key])
                    np.testing.assert_array_equal(z, obs["z" + key])
                else:
                    extra["idx" + key], extra["z" + key] = idx, z
            packed = encode(obs, extra)
            restored = decode(obs, packed)
            for k, v in extra.items():
                np.testing.assert_array_equal(v, restored[k])
            add(dst, "extra/" + name + ".npz", packed)
        errors = {c: [] for c in ("cam0", "cam1", "cam2")}

        def integrate(names, label):
            camera = names[0][:4]
            R_CI = np.asarray(m["calibration"][camera]["T_cam_lidar"])[:3, :3] @ R_IL.T
            data = {}
            for tag, lag in [("", 0.0), ("_delayed", 1.6)]:
                motion = empty_motion(len(names))
                for j, (a, b) in enumerate(zip(names, names[1:]), 1):
                    t0, t1 = frames[a]["timestamp"] - lag, frames[b]["timestamp"] - lag
                    if t0 < imu[0, 0]:
                        continue
                    values = preintegrate_imu_segment(
                        imu[:, 0], imu[:, 1:4], imu[:, 4:7], t0, t1, R_CI
                    )
                    for k, v in zip(motion, values):
                        motion[k][j] = v
                    motion["imu_valid"][j] = 1
                    if lag == 0 and (camera != "cam0" or label == "continuous"):
                        A, B = (np.asarray(frames[x]["T_world_cam"])[:3, :3] for x in (a, b))
                        errors[camera].append(
                            np.rad2deg(
                                Rotation.from_matrix(
                                    Rotation.from_rotvec(values[0]).as_matrix().T @ A.T @ B
                                ).magnitude()
                            )
                        )
                data.update({k + tag: v for k, v in motion.items()})
            add(dst, "imu/" + label + ".npz", data)

        integrate(m["cam0"], "continuous")
        for w in m["windows"]:
            integrate(w["frames"], w["id"])
        med = {c: float(np.median(v)) for c, v in errors.items()}
        assert max(med.values()) < 0.30, med
        receipt = dict(
            m0_sha256=M0_DIGEST,
            windows=len(m["windows"]),
            frames=len(frames),
            cam0=len(m["cam0"]),
            targets=targets,
            frustum=frustum,
            overlap_firings=0,
            cam_rotation_median_deg=med,
            cam_intervals={c: len(v) for c, v in errors.items()},
            delay_s=1.6,
            bias="zero",
            scan_end_causal=True,
        )
        add(dst, "m1.json", json.dumps(receipt, sort_keys=True).encode())
    os.replace(tmp, dest)
    print(
        json.dumps(
            dict(
                **receipt,
                bytes=dest.stat().st_size,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
        ),
        flush=True,
    )
    assert not torch.cuda.is_initialized()
    return dest


if __name__ == "__main__":
    pack()
