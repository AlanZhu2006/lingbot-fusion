"""CPU OQ01 ring sweep. Run from the repo with python -B -m token_field.bench.run_fastlio_ring_sweep."""
import json
import os
import shutil
import subprocess
import tarfile
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from token_field.lio.stage_rings import HEADER, ROOT, RUN, SOURCE
from token_field.m1.oq_metrics import trajectory

OUT = ROOT / "runs/token-field-sota-bench/fast_lio_extra"
ARCHIVE = ROOT / "runs/token-field-gate-m1/oq01_m1_data.tar"
BASELINE = ROOT / "runs/token-field-gate-m0/gpu/trajectory.json"


def common_data():
    with tarfile.open(ARCHIVE) as tar:
        meta = json.load(tar.extractfile("manifest.json"))
    frames = [meta["frames"][key] for key in meta["cam0"]]
    times = np.array([f["timestamp"] for f in frames])
    assert len(times) == 352 and np.all(np.diff(times) > 0)
    truth = np.array([f["T_world_cam"] for f in frames])
    return times, truth, np.array(meta["calibration"]["cam0"]["T_cam_lidar"])


def score(rows, times, truth, extr):
    if not np.isfinite(rows[:, :8]).all() or not np.all(np.diff(rows[:, 0]) > 0):
        raise ValueError("nonfinite pose or non-increasing pose time")
    if not rows[0, 0] <= times[0] < times[-1] <= rows[-1, 0]:
        raise ValueError("trajectory does not bracket the full cam0 span")
    T = np.tile(np.eye(4), (len(times), 1, 1))
    T[:, :3, :3] = Slerp(rows[:, 0], Rotation.from_quat(rows[:, 4:8]))(times).as_matrix()
    T[:, :3, 3] = np.stack([np.interp(times, rows[:, 0], x) for x in rows[:, 1:4].T], 1)
    return trajectory(T @ np.linalg.inv(extr), truth)


def numbers(d):
    for v in d.values():
        if isinstance(v, dict):
            yield from numbers(v)
        else:
            yield float(v)


def stage(dst):
    dst.mkdir()
    index = np.loadtxt(SOURCE / "scan_index.txt")
    with ExitStack() as stack:
        streams = {}
        for step in (2, 16):
            sub = dst / f"ring{64 // step:02}"
            sub.mkdir()
            cfg = yaml.safe_load((SOURCE / "fast.yaml").read_text())
            cfg["preprocess"]["scan_line"] = 64 // step
            cfg["point_filter_num"] = 1
            (sub / "fast.yaml").write_text(yaml.safe_dump(cfg))
            shutil.copyfile(SOURCE / "imu.txt", sub / "imu.txt")
            streams[step] = (stack.enter_context((sub / "spins.bin").open("wb")),
                             stack.enter_context((sub / "scan_index.txt").open("w")))
        src = stack.enter_context((SOURCE / "spins.bin").open("rb"))
        for start, end, count, maxring in index:
            t, n = HEADER.unpack(src.read(HEADER.size))
            assert (t, n) == (start, count)
            raw = np.frombuffer(src.read(n * 24), "<f4").reshape(n, 6)
            rings = raw[:, 5].astype(int)
            assert np.array_equal(rings, raw[:, 5]) and 0 <= rings.min() <= rings.max() == maxring < 64
            assert t + float(raw[-1, 4]) == end and np.all(np.diff(raw[:, 4]) >= 0)
            for step, (binary, idx) in streams.items():
                pts = raw[rings % step == 0]
                pts[:, 5] /= step
                assert pts[-1, 4] > 0
                binary.write(HEADER.pack(t, len(pts)))
                binary.write(pts.tobytes())
                idx.write(f"{t:.9f} {t + float(pts[-1, 4]):.9f} {len(pts)} {int(pts[:, 5].max())}\n")
        assert not src.read(1)


def replay(name, data):
    out = OUT / name
    out.mkdir()
    (out / "deskew").mkdir()
    (out / "Log").mkdir()
    staged = OUT / "inputs" / name
    cmd = ["docker", "run", "--rm", "--pull=never", "--runtime=runc", "--network=none",
           "--user", f"{os.getuid()}:{os.getgid()}", "--memory=16g", "--memory-swap=16g",
           "--cpus=3", "-e", "CUDA_VISIBLE_DEVICES=", "-e", "HOME=/tmp", "-e", "ROS_HOME=/out/ros",
           "-e", "ROS_HOSTNAME=localhost", "-e", "LIO_INPUT=/input", "-e", "LIO_OUT=/out",
           "-e", "LIO_EXPORT_STRIDE=999999", "-v", f"{RUN}/catkin:/catkin:ro",
           "-v", f"{staged}:/input:ro", "-v", f"{out}:/out",
           "-v", f"{out}/Log:/catkin/src/fast_lio/Log", "-w", "/catkin",
           "ros:noetic-perception", "bash", "-ec", """
source devel/setup.bash
roscore >/out/master.log 2>&1 &
for i in {1..50}; do if rosparam list >/dev/null 2>&1; then break; fi; sleep .2; done
rosparam load /input/fast.yaml
exec devel/lib/fast_lio/fastlio_mapping
"""]
    with (out / "replay.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    record = dict(source="new replay", exit_code=result.returncode, log=f"{name}/replay.log")
    try:
        rows = np.loadtxt(out / "poses.txt", ndmin=2)
        times = data[0]
        record.update(pose_rows=len(rows), first_pose_s=rows[0, 0], last_pose_s=rows[-1, 0],
                      covered_frames=int(((times >= rows[0, 0]) & (times <= rows[-1, 0])).sum()),
                      last_scan_id=int(rows[-1, -1]), min_effective_features=float(rows[:, 8].min()),
                      zero_feature_poses=int((rows[:, 8] == 0).sum()))
        if result.returncode:
            raise RuntimeError(f"Docker replay exited {result.returncode}")
        if record["last_scan_id"] != len(np.loadtxt(staged / "scan_index.txt")) - 1:
            raise ValueError("replay ended before final scan")
        record["metrics"] = score(rows, *data)
        record["status"] = "scored"
    except (OSError, IndexError, ValueError, RuntimeError, np.linalg.LinAlgError) as err:
        record.update(status="failed", error=str(err), log_tail=(out / "replay.log").read_text(errors="replace")[-4000:])
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = common_data()
    baseline = json.loads(BASELINE.read_text())["fastlio_common_times_cam0"]
    results = {}
    summary = dict(frames=len(data[0]), cam0_range_s=data[0][[0, -1]].tolist(),
                   archive=str(ARCHIVE.relative_to(ROOT)), reference=str(BASELINE.relative_to(ROOT)),
                   results=results)
    for rings in (64, 16, 8):
        name = f"ring{rings:02}"
        metrics = score(np.loadtxt(RUN / name / "poses.txt"), *data)
        ref = baseline[str(rings)]
        assert metrics.keys() == ref.keys()
        # Compare named metrics regardless of serialization order.
        ordered = {k: ({i: ref[k][i] for i in v} if isinstance(v, dict) else ref[k]) for k, v in metrics.items()}
        delta = float(np.max(np.abs(np.array(list(numbers(metrics))) - list(numbers(ordered)))))
        assert delta < 1e-9, (name, delta)
        results[name] = dict(source="rescored archived poses", status="scored", metrics=metrics, parity_max_abs=delta)
    with TemporaryDirectory(dir=OUT) as tmp:
        dest = Path(tmp) / "inputs"
        stage(dest)
        dest.rename(OUT / "inputs")
    for name in ("ring32", "ring04"):
        results[name] = replay(name, data)
        (OUT / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(name, results[name], flush=True)
    return int(any(r["status"] != "scored" for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
