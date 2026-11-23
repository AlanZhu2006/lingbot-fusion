"""Prepare the raw Hesai per-return times and Alphasense IMU for upstream FAST-LIO2."""

import json
import struct
import sys
import zipfile
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

root = Path(sys.argv[1])
out = root / "input"
out.mkdir(exist_ok=True)
imu = np.loadtxt(root / "raw/imu.csv", delimiter=",", skiprows=1)
times = imu[:, 0] + imu[:, 1] * 1e-9
assert np.all(np.diff(times) > 0)
np.savetxt(out / "imu.txt", np.column_stack([times, imu[:, 2:]]), fmt="%.9f")
cal = yaml.safe_load((root / "raw/cam-lidar-imu.yaml").read_text())["cam0"]
CI = np.eye(4)
CI[:3, :3] = Rotation.from_quat(cal["C_q_CI"]).as_matrix()
CI[:3, 3] = cal["C_r_CI"]
CL = np.array(cal["T_cam_lidar"])
IL = np.linalg.inv(CI) @ CL
conf = dict(
    common=dict(
        lid_topic="/hesai",
        imu_topic="/imu",
        time_sync_en=False,
        time_offset_lidar_to_imu=0.0,
    ),
    preprocess=dict(
        lidar_type=2, scan_line=32, scan_rate=10, timestamp_unit=0, blind=0.7
    ),
    mapping=dict(
        acc_cov=0.1,
        gyr_cov=0.1,
        b_acc_cov=0.0001,
        b_gyr_cov=0.0001,
        fov_degree=360.0,
        det_range=80.0,
        extrinsic_est_en=False,
        extrinsic_T=IL[:3, 3].tolist(),
        extrinsic_R=IL[:3, :3].ravel().tolist(),
    ),
    publish=dict(
        path_en=False,
        scan_publish_en=False,
        dense_publish_en=False,
        scan_bodyframe_pub_en=False,
    ),
    pcd_save=dict(pcd_save_en=False),
    feature_extract_enable=False,
    point_filter_num=3,
    max_iteration=4,
    filter_size_surf=0.30,
    filter_size_map=0.30,
    cube_side_length=300.0,
)
(out / "fast.yaml").write_text(yaml.safe_dump(conf))
records = []
invalid_clocks = 0
no_imu = 0
with (
    zipfile.ZipFile(root / "raw/lidar-clouds.zip") as archive,
    (out / "spins.partial").open("wb") as stream,
):
    entries = sorted(
        (float(Path(n).stem), n) for n in archive.namelist() if n.endswith(".pcd")
    )
    for stamp, name in entries:
        header, payload = archive.read(name).split(b"DATA binary\n", 1)
        fields = {
            v[0]: v[1:] for line in header.decode().splitlines() if (v := line.split())
        }
        dtype = np.dtype(
            [
                (
                    f if f != "_" else f"pad{i}",
                    {"F": "<f", "U": "<u", "I": "<i"}[t] + sz,
                    (int(c),),
                )
                for i, (f, t, sz, c) in enumerate(
                    zip(
                        fields["FIELDS"],
                        fields["TYPE"],
                        fields["SIZE"],
                        fields["COUNT"],
                    )
                )
            ]
        )
        count = int(fields["POINTS"][0])
        padding = payload[count * dtype.itemsize :]
        if len(padding) > 4096 or any(padding):
            raise ValueError(f"Unexpected PCD trailer in {name}")
        p = np.frombuffer(payload, dtype, count=count)
        assert len(p) == int(fields["POINTS"][0])
        x = np.column_stack(
            [p[k].ravel() for k in ["x", "y", "z", "intensity", "timestamp", "ring"]]
        )
        timed = np.abs(x[:, 4] - stamp) < 0.25
        invalid_clocks += int((~timed).sum())
        x = x[timed & np.isfinite(x).all(1) & (np.linalg.norm(x[:, :3], axis=1) > 0.01)]
        x = x[np.argsort(x[:, 4], kind="stable")]
        start = x[0, 4]
        end = x[-1, 4]
        assert abs(stamp - start) < 0.25 and end - start < 0.25, (name, start, end)
        if start < times[0] or end + 0.006 > times[-1]:
            no_imu += 1
            continue
        if records and records[-1][0] >= start:
            raise ValueError(f"Non-monotone scan clock in {name}")
        x[:, 4] -= start
        stream.write(struct.pack("<dI", start, len(x)))
        stream.write(x.astype("<f4").tobytes())
        records.append([start, end, len(x), int(x[:, 5].max())])
(out / "spins.partial").replace(out / "spins.bin")
np.savetxt(out / "scan_index.txt", records, fmt=["%.9f", "%.9f", "%d", "%d"])
rings = int(max(r[3] for r in records)) + 1
conf["preprocess"]["scan_line"] = rings
(out / "fast.yaml").write_text(yaml.safe_dump(conf))
print(
    json.dumps(
        dict(
            raw_spins=len(entries),
            without_full_imu=no_imu,
            invalid_clock_returns=invalid_clocks,
            spins=len(records),
            imu=len(imu),
            rings=rings,
            first=records[0],
            last=records[-1],
            imu_first=times[0],
            imu_last=times[-1],
        )
    ),
    flush=True,
)
