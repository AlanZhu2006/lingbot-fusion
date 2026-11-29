"""Isolate the logged event-1 kinetic energy using one prediction, without a graph."""
import json
from pathlib import Path
import sys


def main():
    archive_numpy = "--archive-numpy" in sys.argv
    if archive_numpy:
        site = "/home/asus/miniconda3/envs/lingbot-map/lib/python3.10/site-packages"
        sys.path.insert(0, site)
    import numpy as np
    if archive_numpy:
        # OQ01 does not use OpenCV, but the assets module imports it.
        import cv2
        sys.path.remove(site)
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from token_field.stage0_implicit.oq01_io import OQ01SpinReader, load_oq01_calib, load_oq01_imu
    from token_field.stage1_diag.assets import CFG, noise
    from token_field.stage1_diag.preintegration import integrate, Node
    reader = OQ01SpinReader()
    start, end = reader.index[0, :2]
    reader.close()
    imu = load_oq01_imu()
    ci = load_oq01_calib()["T_ci"]
    prefix = (imu["t"] <= start) & (imu["t"] >= start - 0.1)
    force = imu["acc"][prefix].mean(0)
    gravity = -CFG.gravity * ci[:3, :3] @ force / np.linalg.norm(force)
    first = Node(ci[:3, :3], np.r_[ci[:3, 3], np.zeros(9)], True)
    pim = integrate(imu["t"], imu["acc"], imu["gyr"], start, end, noise("oq01"),
                    np.r_[first.bg, first.ba])
    second = pim.predict(first, gravity)
    residual = pim.factor(first, second, gravity)[0][:9]
    print(json.dumps(dict(executable=sys.executable, numpy=np.__version__,
                          numpy_path=np.__file__, kinetic_energy=float(residual @ residual))))


if __name__ == "__main__":
    main()
