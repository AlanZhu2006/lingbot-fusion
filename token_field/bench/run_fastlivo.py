"""Replay FAST-LIVO2 on the four OQ01 physical ring patterns. Build with build_fastlivo.sh first."""
import argparse
import json
import os
import re
import subprocess
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from token_field.bench.run_fastlio_ring_sweep import ARCHIVE, OUT as LIO_OUT, ROOT, RUN, SOURCE, common_data
from token_field.m1.oq_metrics import trajectory

OUT = LIO_OUT.parent / "fast_livo2"
CACHE = Path("/home/alan/.cache/sota_bench_repos")


def prepare():
    cam = OUT / "camera"
    cam.mkdir(exist_ok=True)
    with tarfile.open(ARCHIVE) as tar:
        meta = json.load(tar.extractfile("manifest.json"))
        K = meta["K"]
        assert meta["size"] == [504, 280] and K == [[252, 0, 251.5], [0, 252, 139.5], [0, 0, 1]]
        lines = []
        for key in meta["cam0"]:
            filename = key + ".jpg"
            (cam / filename).write_bytes(tar.extractfile("rgb/" + filename).read())
            lines.append(f"{meta['frames'][key]['timestamp']:.17g} {filename}\n")
        (cam / "images.txt").write_text("".join(lines))
    return dict(cam_model="Pinhole", cam_width=504, cam_height=280, scale=1.0,
                cam_fx=252., cam_fy=252., cam_cx=251.5, cam_cy=139.5,
                cam_d0=0., cam_d1=0., cam_d2=0., cam_d3=0.)


def run(rings, camera_params, data):
    name = f"ring{rings:02}"
    out = OUT / name
    out.mkdir()
    (out / "Log").mkdir()
    staged = (LIO_OUT if rings == 4 else RUN) / "inputs" / name
    fast = yaml.safe_load((staged / "fast.yaml").read_text())
    cfg = yaml.safe_load((CACHE / "FAST-LIVO2/config/NTU_VIRAL.yaml").read_text())
    times, truth, extr = data
    cfg["common"].update(img_topic="/cam0", imu_topic="/imu", lid_topic="/hesai")
    cfg["time_offset"] = dict(img_time_offset=0., imu_time_offset=0., lidar_time_offset=0., exposure_time_init=0.)
    cfg["extrin_calib"] = dict(extrinsic_T=fast["mapping"]["extrinsic_T"], extrinsic_R=fast["mapping"]["extrinsic_R"],
                               Rcl=extr[:3, :3].ravel().tolist(), Pcl=extr[:3, 3].tolist())
    cfg["preprocess"].update(lidar_type=2, scan_line=rings, point_filter_num=fast["point_filter_num"],
                             blind=fast["preprocess"]["blind"], filter_size_surf=fast["filter_size_surf"])
    cfg["imu"].update(gyr_cov=fast["mapping"]["gyr_cov"], acc_cov=fast["mapping"]["acc_cov"])
    cfg["evo"]["pose_output_en"] = False
    cfg["publish"]["dense_map_en"] = False
    # 14-pixel cells tile the rectified viewport exactly.
    cfg["vio"]["grid_size"] = 14
    cfg["laserMapping"] = camera_params
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    memory = "44g" if rings == 64 else "16g"
    cmd = ["docker", "run", "--rm", "--pull=never", "--runtime=runc", "--network=none", "--cpus=3",
           f"--memory={memory}", f"--memory-swap={memory}", "--user", f"{os.getuid()}:{os.getgid()}",
           "-e", "CUDA_VISIBLE_DEVICES=", "-e", "HOME=/tmp", "-e", "ROS_HOME=/out/ros",
           "-e", "ROS_HOSTNAME=localhost", "-e", "OMP_NUM_THREADS=3", "-e", "OMP_THREAD_LIMIT=3",
           "-v", f"{OUT}/catkin:/catkin:ro", "-v", f"{CACHE}:/repos:ro", "-v", f"{staged}:/input:ro",
           "-v", f"{OUT}/camera:/camera:ro", "-v", f"{out}:/out", "-v", f"{out}/Log:/catkin/src/fast_livo/Log",
           "-w", "/catkin", "ros:noetic-perception", "bash", "-ec", """
source /opt/ros/noetic/setup.bash
source /catkin/devel/setup.bash
export LD_LIBRARY_PATH=/catkin/local_deps/lib:$LD_LIBRARY_PATH
roscore >/out/master.log 2>&1 &
for i in {1..50}; do if rosparam list >/dev/null 2>&1; then break; fi; sleep .2; done
rosparam load /out/config.yaml
exec catchsegv devel/lib/fast_livo/oq01_replay
"""]
    with (out / "replay.log").open("w") as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    rec = dict(exit_code=result.returncode, log=f"{name}/replay.log", config=f"{name}/config.yaml")
    try:
        rows = np.loadtxt(out / "poses.txt", ndmin=2)
        rec["pose_rows"] = len(rows)
        if result.returncode:
            raise RuntimeError(f"replay exited {result.returncode}")
        assert rows.shape == (352, 9) and np.isfinite(rows).all() and np.all(np.diff(rows[:, 0]) > 0)
        rec["max_ros_timestamp_difference_s"] = float(np.max(np.abs(rows[:, 0] - times)))
        assert rec["max_ros_timestamp_difference_s"] <= 5e-7
        T = np.tile(np.eye(4), (len(times), 1, 1))
        T[:, :3, :3] = Rotation.from_quat(rows[:, 4:8]).as_matrix()
        T[:, :3, 3] = rows[:, 1:4]
        log = (out / "replay.log").read_text()
        updates = re.findall(r"effective feature num: (\d+) average residual: [^\n]*\n\[ LIO \] Update Voxel Map", log)
        assert len(updates) == rows[-1, 8]
        rec["zero_lidar_correspondence_updates"] = updates.count("0")
        rec["last_mapped_update_with_lidar_correspondences"] = max(
            (i for i, count in enumerate(updates, 1) if int(count)), default=None)
        rec["frames_retrieving_visual_points"] = sum(
            int(n) > 0 for n in re.findall(r"Retrieve (\d+) points from visual sparse map", log))
        rec["metrics"] = trajectory(T @ np.linalg.inv(extr), truth)
        rec.update(status="scored", mapped_lio_updates=int(rows[-1, 8]),
                   initialization_exposures=int(np.count_nonzero(rows[:, 8] == 0)))
    except (OSError, AssertionError, ValueError, RuntimeError) as err:
        rec.update(status="failed", error=repr(err), log_tail=(out / "replay.log").read_text(errors="replace")[-3000:])
    return rec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rings", nargs="*", type=int, default=[64, 16, 8, 4])
    args = parser.parse_args()
    assert set(args.rings) <= {64, 16, 8, 4}
    data = common_data()
    params = prepare()
    path = OUT / "summary.json"
    report = json.loads(path.read_text()) if path.exists() else dict(
        build="built fastlivo_mapping and oq01_replay", sequence="OQ01 cam0", frames=352,
        build_log="build_noetic_abi.log", build_compatibility="Sophus std::complex setters; x86-64 compiler target matching Noetic PCL.",
        earlier_attempts={"native_abi": "initial_attempt/summary.json", "backtrace": "native_abi_diagnostic/ring04/replay.log"},
        camera_median_interval_s=float(np.median(np.diff(data[0]))),
        camera_max_interval_s=float(np.diff(data[0]).max()),
        revisions={k: subprocess.check_output(["git", "-C", str(CACHE/k), "rev-parse", "HEAD"], text=True).strip()
                   for k in ("Sophus", "rpg_vikit", "FAST-LIVO2")},
        transport="In-process sensor callbacks, stock sync_packages and mapper stages. One post-VIO state per exposure including the initialized first pose.",
        pose_frame="T_world_imu @ T_imu_lidar @ inv(T_cam_lidar)", camera_source=str(ARCHIVE.relative_to(ROOT)),
        results={})
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(run, n, params, data): n for n in args.rings}
        for future in as_completed(futures):
            name = f"ring{futures[future]:02}"
            report["results"][name] = future.result()
            temp = path.with_suffix(".tmp")
            temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            temp.replace(path)
            print(name, report["results"][name], flush=True)
    return int(any(r["status"] != "scored" for r in report["results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
