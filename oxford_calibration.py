"""Compare camera-frame ranges projected from PCD to Oxford's published fisheye depth pixels."""

import argparse
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np
from scipy.spatial import cKDTree

from oxford_events import PREFIX, SEQ, RangeFile


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument(
        "--camera-config",
        type=Path,
        default=Path(
            "/home/asus/datasets/oxford_spires/observatory_quarter_01/colmap_raw/transforms_colmap.json"
        ),
    )
    args = p.parse_args()
    settings = json.loads(args.camera_config.read_text())["frames"]
    frames = {
        Path(x["file_path"]).name: x for x in settings if "cam0_" in x["file_path"]
    }
    url = PREFIX + f"sequences/{SEQ}/processed/lidar-depths/depths_euc.zip"
    result = []
    with zipfile.ZipFile(RangeFile(url)) as archive:
        for event in sorted((args.root / "events").iterdir()):
            info = json.loads((event / "event.json").read_text())
            filename = info["sync"][0]["rgb"]
            member = "depths_euc/cam0/" + Path(filename).with_suffix(".png").name
            raw = archive.read(member)
            official = (
                cv2.imdecode(
                    np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED
                ).astype(float)
                / 256.0
            )
            f = frames[filename]
            with np.load(event / "observations.npz") as o:
                cloud = o["scan_0"].astype(float)
            cloud = cloud[(cloud[:, 2] > 0.25) & (np.linalg.norm(cloud, axis=1) < 12)]
            K = np.array(
                [[f["fl_x"], 0, f["cx"]], [0, f["fl_y"], f["cy"]], [0, 0, 1.0]]
            )
            D = np.array([f["k" + str(i)] for i in range(1, 5)])
            uv = cv2.fisheye.projectPoints(cloud[None], np.zeros(3), np.zeros(3), K, D)[
                0
            ][0]
            y, x = np.nonzero(official)
            dist, idx = cKDTree(np.c_[x, y]).query(uv)
            keep = dist < 1.5
            error = abs(
                np.linalg.norm(cloud[keep], axis=1)
                - official[y[idx[keep]], x[idx[keep]]]
            )
            if len(error) < 100:
                raise ValueError(f"Insufficient overlap for {filename}")
            result.append(
                dict(
                    event=event.name,
                    reference_pixels=len(error),
                    median_abs_m=float(np.median(error)),
                    p90_abs_m=float(np.quantile(error, 0.9)),
                )
            )
    (args.root / "calibration.json").write_text(json.dumps(result, indent=2))
    print(result)
