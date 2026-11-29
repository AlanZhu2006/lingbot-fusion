"""Stage 2 ordered RGB-only probe. Run using the lingbot-map interpreter and upstream on PYTHONPATH."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import tarfile
import time

import cv2
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation

from token_field.stage0_lingbot_v2.math_utils import cover_resize_with_K
from .stream import Stream

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/stage2-s20-20261128"
UPSTREAM = Path("/home/asus/Research/lingbot-map-v2-ref")
CHECKPOINT = ROOT / "weights/lingbot-map-v2/model_weights.pt"
SHA = "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27"
OQ_SHA = "7c25af509bc3d3514893a7632d99d895e755f65b60bb2c53881e7ce4d2ca333a"
HILTI = Path("/home/asus/datasets/hilti_trimble_2026")
DATES = ("2025-06-18", "2025-07-07")
JUNE_BYTES = 2924335104
HF_TREE = "https://huggingface.co/api/datasets/Hilti-Research/hilti-trimble-slam-challenge-2026/tree/main/data/floor_6/2025-06-18/run_1/rosbag"
K_RECT = np.array([[252, 0, 251.5], [0, 252, 139.5], [0, 0, 1]], dtype=np.float64)


def oq_inputs():
    path = ROOT / "runs/token-field-gate-m1/oq01_m1_data.tar"
    if hashlib.sha256(path.read_bytes()).hexdigest() != OQ_SHA:
        raise ValueError("OQ packet digest mismatch")
    with tarfile.open(path, "r:*") as tar:
        meta = json.load(tar.extractfile("manifest.json"))
        names, intrinsics = meta["cam0"], np.array(meta["K"])
        del meta
        if len(names) != 352 or len(set(names)) != 352:
            raise ValueError("expected 352 unique exposures")
        frames = []
        for name in names:
            raw = np.frombuffer(tar.extractfile(f"rgb/{name}.jpg").read(), dtype=np.uint8)
            rgb = cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            frames.append(cover_resize_with_K(rgb, intrinsics, (512, 288))[0])
    return np.stack(frames), names


def calibration():
    text = (HILTI / "camera_calibration/kalibr_imucam_chain.yaml").read_text()
    return yaml.safe_load(text.split("\n", 1)[1]), Rotation.from_euler(
        "x", -45, degrees=True
    ).as_matrix() @ np.diag([-1.0, -1.0, 1.0])


def sample_indices(count):
    return range(0, count, 10)


def bag(date):
    return HILTI / f"data/floor_6/{date}/run_1/rosbag/rosbag.db3"


def hilti_inputs():
    from rosbags.typesys import Stores, get_typestore

    if bag(DATES[0]).stat().st_size != JUNE_BYTES:
        raise ValueError("June bag differs from the exact published length")
    store = get_typestore(Stores.ROS2_JAZZY)
    calib, rect = calibration()
    fx, fy, cx, cy = calib["cam1"]["intrinsics"]
    intrinsic = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    maps = cv2.fisheye.initUndistortRectifyMap(
        intrinsic, np.array(calib["cam1"]["distortion_coeffs"]), rect, K_RECT, (504, 280), cv2.CV_32FC1
    )
    frames, sessions, stamps, indices = [], [], [], []
    for date, count in zip(DATES, (2207, 2283)):
        db = sqlite3.connect(bag(date).as_uri() + "?mode=ro&immutable=1", uri=True)
        try:
            (tid,) = db.execute("SELECT id FROM topics WHERE name='/cam1/image_raw/compressed'").fetchone()
            ids = db.execute(
                "SELECT id FROM messages WHERE topic_id=? ORDER BY timestamp,id", (tid,)
            ).fetchall()
            if len(ids) != count:
                raise ValueError(f"{date} cam1 count {len(ids)} != {count}")
            for i in sample_indices(count):
                (blob,) = db.execute("SELECT data FROM messages WHERE id=?", ids[i]).fetchone()
                msg = store.deserialize_cdr(blob, "sensor_msgs/msg/CompressedImage")
                stamp = msg.header.stamp
                bgr = cv2.imdecode(msg.data, cv2.IMREAD_COLOR)
                if bgr.shape[:2] != (1440, 1472):
                    raise ValueError(f"{date} unexpected cam1 image dimensions")
                rgb = cv2.cvtColor(cv2.remap(bgr, *maps, cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                frames.append(cover_resize_with_K(rgb, K_RECT, (512, 288))[0])
                sessions.append(date)
                stamps.append(stamp.sec * 10**9 + stamp.nanosec)
                indices.append(i)
        finally:
            db.close()
    sessions, stamps = np.array(sessions), np.array(stamps, dtype=np.int64)
    if any(np.any(np.diff(stamps[sessions == d]) <= 0) for d in DATES):
        raise ValueError("cam1 header times out of order")
    return np.stack(frames), dict(sessions=sessions, stamps_ns=stamps, sensor_indices=np.array(indices))


def tensor(rgb):
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255)[None, None].to("cuda:0")


def trajectory(native, dataset, frames, arm, *, shadow=False):
    from .score import write_json

    name = f"{dataset}_{arm}" + ("_shadow" if shadow else "")
    path = OUT / name
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    is_oq = dataset == "oq01"
    source = (30, 46) if is_oq else (0, 221)
    s = Stream(native, arm, len(frames), 290 if is_oq else 221, source, shadow=shadow)
    poses, timings, disposable = [], {}, {}
    total = time.perf_counter()
    for start in [0, *range(8, len(frames))]:
        if is_oq and start == 300 and shadow:
            for label, selection in (("near", (30, 46)), ("far", (100, 116))):
                disposable[label] = s.step(tensor(frames[start]), selection=selection)
        tic = time.perf_counter()
        images = (
            torch.cat([tensor(rgb) for rgb in frames[:8]], dim=1) if start == 0 else tensor(frames[start])
        )
        poses.append(s.step(images))
        if start in (72, 300):
            timings[str(start)] = dict(
                step_ms=1000 * (time.perf_counter() - tic), cumulative_s=time.perf_counter() - total
            )
        if start in (0, 72, 150, 221, 290, 300, len(frames) - 1):
            print(name, start, "seconds", round(time.perf_counter() - total, 2), flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - total
    result = dict(
        arm=arm,
        shadow=shadow,
        frames=len(frames),
        elapsed_s=elapsed,
        ms_frame=elapsed * 1000 / len(frames),
        checkpoints=timings,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
    )
    np.savez(path.with_suffix(".npz"), poses_c2w=np.concatenate(poses), **disposable)
    if s.observations:
        layers = np.arange(12, 24) if arm == "U12" and not shadow else np.arange(24)
        np.savez_compressed(
            OUT / (name + "_attention.npz"),
            values=np.stack(s.observations),
            frames=np.arange(s.diag_start, len(frames)),
            layers=layers,
        )
    if s.parity:
        result["frame72_split_checks_by_layer"] = s.parity
    write_json(path.with_suffix(".json"), result)
    return np.concatenate(poses)


def short_reference(native, frames, target):
    from token_field.stage0_lingbot_v2.sdpa_stream import SDPACausalStream
    from torch.overrides import TorchFunctionMode
    from torch.nn.attention import SDPBackend, sdpa_kernel

    class SameGlobalKernel(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            if func is torch.nn.functional.scaled_dot_product_attention:
                q, k = args[:2]
                if q.shape[-2] == 8 * 581 or q.shape[-2] == 581 and q.shape[-2] != k.shape[-2]:
                    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        return func(*args, **kwargs)
            return func(*args, **kwargs)

    stream = SDPACausalStream(native, scale_frames=8, window=80, export_layer11=False)
    poses = []
    for rgb in frames[:80]:
        with SameGlobalKernel():
            res = stream.step(tensor(rgb), depth=False)
        if res is not None:
            poses.extend(res["poses_c2w"])
    err = np.abs(np.array(poses) - target[:80])
    return dict(
        frames=80,
        kernel="PyTorch Flash SDPA",
        bf16_pose_max_abs=float(err.max()),
        first_eviction_pose_max_abs=float(err[72].max()),
    )


def run(dataset):
    from lingbot_map2.models.gcr_stream import load_model
    from . import score

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    if dataset == "oq01":
        frames, ids = oq_inputs()
        np.savez(OUT / "oq01_input.npz", ids=ids)
    else:
        frames, manifest = hilti_inputs()
        np.savez(OUT / "hilti_input.npz", **manifest)
    config = UPSTREAM / "configs/base-streaming.json"
    if json.loads(config.read_text())["sha256"] != SHA:
        raise ValueError("checkpoint config differs from stage 0")
    model = load_model(
        CHECKPOINT,
        config=config,
        device="cuda:0",
        compile=False,
        depth=False,
        width=512,
        height=288,
        max_frames=len(frames),
    )
    for arm in ("D", "U12", "F24"):
        pose = trajectory(model._native, dataset, frames, arm)
        if dataset == "oq01" and arm == "D":
            truth = score.oq_truth(ids)
            measured = score.oq_score(pose, truth)
            score.write_json(
                OUT / "oq01_D_check.json",
                dict(
                    measured=measured,
                    archive=score.archive_values(),
                    deviations={k: measured[k] - v for k, v in score.ARCHIVE_CHECK.items()},
                ),
            )
            print("D check", measured, flush=True)
    if dataset == "oq01":
        score.write_json(OUT / "short_reference.json", short_reference(model._native, frames, pose))
    # Separate D replay pays for full shadow storage. It also supplies U12 layers 0..11,
    # which have exactly D's trajectory below the first intervention.
    shadow_pose = trajectory(model._native, dataset, frames, "D", shadow=True)
    with np.load(OUT / f"{dataset}_D.npz") as f:
        mismatch = float(np.abs(shadow_pose - f["poses_c2w"]).max())
    score.write_json(OUT / f"{dataset}_shadow_check.json", dict(max_abs_pose_vs_D=mismatch))
    if mismatch != 0:
        raise RuntimeError(f"disposable/diagnostic D pass changed poses by {mismatch}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["oq01", "hilti"])
    run(parser.parse_args().dataset)
