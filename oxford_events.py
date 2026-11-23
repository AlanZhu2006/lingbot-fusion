"""Stage two Oxford Spires RGB/Hesai revisit events using only the required synced PCD members."""

import argparse
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from prepare import front_samples

REV = "03f4382308333aa70c3253f12acd3fbf0c7c4a15"
PREFIX = f"https://huggingface.co/datasets/ori-drs/oxford_spires_dataset/resolve/{REV}/"
SEQ = "2024-03-13-observatory-quarter-01"
ARCHIVE = (
    PREFIX
    + f"sequences/{SEQ}/processed/lidar-undistortion/undist-clouds-image-synced.zip"
)


class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        self.offset = 0
        with self.request(0, 0) as res:
            self.size = int(res.headers["Content-Range"].split("/")[-1])

    def request(self, a, b):
        return urllib.request.urlopen(
            urllib.request.Request(
                self.url + f"?part={a}-{b}", headers={"Range": f"bytes={a}-{b}"}
            ),
            timeout=75,
        )

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.offset = (
            offset
            if whence == 0
            else self.offset + offset
            if whence == 1
            else self.size + offset
        )
        return self.offset

    def tell(self):
        return self.offset

    def read(self, n=-1):
        if n == 0 or self.offset >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.offset + n - 1)
        with self.request(self.offset, end) as r:
            if (
                r.headers.get("Content-Range")
                != f"bytes {self.offset}-{end}/{self.size}"
            ):
                raise ValueError("Server did not honor byte range")
            data = r.read()
        if len(data) != end - self.offset + 1:
            raise IOError("Incomplete range")
        self.offset = end + 1
        return data


def xyz(binary):
    header, payload = binary.split(b"DATA binary\n", 1)
    if (
        b"FIELDS x y z intensity timestamp ring" not in header
        or b"SIZE 4 4 4 4 8 2" not in header
    ):
        raise ValueError(header)
    dtype = np.dtype(
        [
            ("point", "<f4", 3),
            ("intensity", "<f4"),
            ("timestamp", "<f8"),
            ("ring", "<u2"),
        ]
    )
    cloud = np.frombuffer(payload, dtype=dtype)["point"]
    return cloud[np.isfinite(cloud).all(axis=1)]


def choose(times, pose, valid):
    pos = pose[:, :3, 3]
    routes = []
    for b in range(4, len(times) - 9):
        if not valid[b : b + 4].all():
            continue
        for a in range(b - 3):
            if not valid[a : a + 2].all() or times[b] - times[a] < 25:
                continue
            if not 0.2 < np.linalg.norm(pos[a] - pos[b]) < 2.2:
                continue
            if pose[a, :3, 2] @ pose[b, :3, 2] < 0.7:
                continue
            far = a + int(np.argmax(np.linalg.norm(pos[a:b] - pos[a], axis=1)))
            if np.linalg.norm(pos[a] - pos[far]) < 5 or not valid[far]:
                continue
            c = b + 3
            if np.linalg.norm(pos[c] - pos[b + 1]) < 0.20:
                continue
            after = np.nonzero(
                (np.arange(len(pos)) > c)
                & valid
                & (np.linalg.norm(pos - pos[a], axis=1) > 3.0)
            )[0]
            if not len(after):
                continue
            if routes and (
                np.linalg.norm(pos[a] - pos[routes[-1][0]]) < 8
                or b - routes[-1][3] < 12
            ):
                continue
            routes.append([a, a + 1, far, b, b + 1, c, int(after[0])])
            break
        if len(routes) == 2:
            break
    if not routes:
        raise ValueError("No matched revisits")
    return routes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--local",
        type=Path,
        default=Path("/home/asus/datasets/oxford_spires/observatory_quarter_01"),
    )
    args = parser.parse_args()
    out = args.output
    (out / "events").mkdir(parents=True, exist_ok=True)
    cache = out / "source"
    cache.mkdir(exist_ok=True)
    calib = cache / "cam-lidar-imu.yaml"
    if not calib.exists():
        calib.write_bytes(
            urllib.request.urlopen(PREFIX + "calibration/cam-lidar-imu.yaml").read()
        )
    ext = np.array(yaml.safe_load(calib.read_text())["cam0"]["T_cam_lidar"])
    conf = json.loads((args.local / "colmap_raw/transforms_colmap.json").read_text())
    frames = {
        Path(f["file_path"]).name: f
        for f in conf["frames"]
        if "cam0_" in f["file_path"]
    }
    paths = sorted((args.local / "images/cam0").glob("*.jpg"))
    times = np.array([float(p.stem) for p in paths])
    tr = np.loadtxt(args.local / "trajectory/hba-tum_cam0.txt")
    idx = abs(times[:, None] - tr[:, 0]).argmin(1)
    poses = np.tile(np.eye(4), (len(times), 1, 1))
    poses[:, :3, 3] = tr[idx, 1:4]
    poses[:, :3, :3] = Rotation.from_quat(tr[idx, 4:8]).as_matrix()
    valid = (abs(times - tr[idx, 0]) < 0.025) & np.array(
        [p.name in frames for p in paths]
    )
    with zipfile.ZipFile(RangeFile(ARCHIVE)) as archive:
        members = [n for n in archive.namelist() if n.endswith(".pcd")]
        timestamps = np.array(
            [float(Path(n).stem[6:].replace("_", ".")) for n in members]
        )
        index = abs(times[:, None] - timestamps).argmin(1)
        valid &= abs(times - timestamps[index]) < 0.025
        usable = np.flatnonzero(valid)
        routes = choose(times[usable], poses[usable], np.ones(len(usable), dtype=bool))
        for count, compact in enumerate(routes):
            route = usable[compact].tolist()
            dest = out / "events" / f"oxford_ObservatoryQuarter_{count}"
            if (dest / "event.json").exists():
                continue
            dest.mkdir(exist_ok=True)
            K = np.array([[168.0, 0, 167.5], [0, 168.0, 125.5], [0, 0, 1.0]])
            color = []
            reference = []
            scans = {}
            sync = []
            for role, i in enumerate(route):
                f = frames[paths[i].name]
                fish = np.array(
                    [[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1.0]]
                )
                distortion = np.array([f["k" + str(j)] for j in range(1, 5)])
                x, y = cv2.fisheye.initUndistortRectifyMap(
                    fish, distortion, np.eye(3), K, (336, 252), cv2.CV_32FC1
                )
                rgb = cv2.cvtColor(cv2.imread(str(paths[i])), cv2.COLOR_BGR2RGB)
                color.append(cv2.remap(rgb, x, y, cv2.INTER_LINEAR))
                member = members[index[i]]
                path = cache / Path(member).name
                if not path.exists():
                    payload = archive.read(member)  # zipfile validates member CRC.
                    pending = path.with_suffix(".part")
                    pending.write_bytes(payload)
                    pending.replace(path)
                points = xyz(path.read_bytes())
                valid_range = np.linalg.norm(points, axis=1)
                points = (
                    points[(valid_range > 0.25) & (valid_range < 40)] @ ext[:3, :3].T
                    + ext[:3, 3]
                )
                depth = np.zeros((252, 336), dtype="f4")
                uv, z = front_samples(points, K, depth.shape)
                depth[uv[:, 1], uv[:, 0]] = z
                reference.append(depth)
                if role in (0, 1, 3, 4):
                    scans["scan_" + str(role)] = points.astype("f4")
                sync.append(
                    dict(
                        rgb=paths[i].name,
                        cloud=member,
                        absolute_offset_ms=1000 * abs(times[i] - timestamps[index[i]]),
                    )
                )
            np.savez_compressed(
                dest / "observations.npz",
                rgb=np.stack(color),
                poses=poses[route],
                K=K,
                **scans,
            )
            np.savez_compressed(
                dest / "reference.npz",
                depth=np.stack(reference).astype("f2"),
                poses=poses[route],
            )
            (dest / "event.json").write_text(
                json.dumps(
                    dict(
                        scene=SEQ,
                        split="oxford",
                        pose_source="HBA trajectory paired to cam0",
                        role_ids=route,
                        association="trajectory-selected revisit",
                        sync=sync,
                        source_revision=REV,
                    ),
                    indent=2,
                )
            )
            print(dest, max(v["absolute_offset_ms"] for v in sync), flush=True)


if __name__ == "__main__":
    main()
