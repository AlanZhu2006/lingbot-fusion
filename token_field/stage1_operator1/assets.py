"""Packet clocks, raw observations and disjoint development likelihood estimates."""

from dataclasses import dataclass, asdict
from functools import lru_cache
from pathlib import Path
import json, tarfile, sqlite3
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from token_field.stage0_implicit.oq01_io import load_oq01_calib, load_oq01_imu
from token_field.bench.pack_extra_benchmarks import load_hilti_imu
from .preintegration import log

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs"
V1 = RUN / "stage1-operator1-cpu"
OUT = RUN / "stage1-operator1-cpu-v2"
ART = RUN / "stage0-lingbot-v2-h200/artifacts"
EXTRA = RUN / "stage0-lingbot-v2-bundle/extra_packets"
HILTI = Path("/home/asus/datasets/hilti_trimble_2026")
HNAME = "hilti_f6_run1"
RGB = ["oxford_blenheim02", "oxford_bodleian02"]


@dataclass(frozen=True)
class Parameters:
    gravity: float = 9.81
    initial_velocity_sd: float = 3.0
    initial_bg_sd: float = 0.05
    initial_ba_sd: float = 1.0
    initial_eta_sd: float = 10.0
    gravity_tilt_prior_rad: float = 1.0
    scale_walk_sd_per_sqrt_s: float = 0.05
    nu: int = 4
    field_h: float = 0.20
    range_sd_m: float = 0.05  # declared return likelihood of the Stage 0 field
    near_m: float = 0.7
    far_m: float = 30.0
    cameras_in_lag: int = 8
    sampled_returns: int = 1536
    pixel_grid: tuple = (16, 12)
    iterations: int = 3
    root_bisections: int = 40


CFG = Parameters()


@lru_cache(None)
def development():
    # Four simulator dev clips, cached with the earlier LingBot frontend. This
    # transfer calibration is independent of all four evaluation trajectories.
    base = RUN / "pilot"
    errors, depths, names = [], [], []
    for path in sorted((base / "features").glob("dev_*.npz")):
        folder = base / "events" / path.stem
        with (
            np.load(path) as a,
            np.load(folder / "observations.npz") as o,
            np.load(folder / "reference.npz") as ref,
        ):
            v = np.tile(np.eye(4), (len(a["c2w"]), 1, 1))
            v[:, :3] = a["c2w"]
            g = o["poses"].astype(float)
            depth, truth = a["depth"].astype(float), ref["depth"].astype(float)
        ratios = [
            np.log(y[m] / x[m])
            for x, y in zip(depth, truth)
            for m in [(x > 0) & (y > 0) & np.isfinite(x) & np.isfinite(y)]
        ]
        mu = np.median(np.concatenate(ratios))
        V, G = np.linalg.inv(v[:-1]) @ v[1:], np.linalg.inv(g[:-1]) @ g[1:]
        e = np.column_stack(
            [
                log(V[:, :3, :3].transpose(0, 2, 1) @ G[:, :3, :3]),
                G[:, :3, 3] * np.exp(-mu) - V[:, :3, 3],
                [np.median(z) - mu for z in ratios[1:]],
            ]
        )
        errors.extend(e[[0, 3]])
        depths.extend([np.mean((z - np.median(z)) ** 2) for z in ratios])
        names.append(path.stem)
    e = np.array(errors)
    cov = e.T @ e / len(e)
    # Only physical A0→A1 and B0→B1 calibration pairs. The away and D views
    # are simulator teleports. Seven isotropic pseudo-samples regularize eight pairs.
    target = np.diag(
        np.repeat([np.trace(cov[:3, :3]) / 3, np.trace(cov[3:6, 3:6]) / 3], 3).tolist()
        + [cov[6, 6]]
    )
    cov = (len(e) * cov + 7 * target) / (len(e) + 7)
    np.linalg.cholesky(cov)
    return cov, float(np.sqrt(np.mean(depths))), names


def parameters():
    cov, sd, names = development()
    return dict(
        **asdict(CFG),
        visual_joint_second_moment=cov.tolist(),
        depth_log_sd=sd,
        calibration_clips=names,
        calibration_domain="Independent pilot LingBot predecessor, simulator dev; cross-model transfer",
        frame_error="per-camera 7D Gaussian covariance M/4. Independent pose edge covariance M[:6,:6]/2. Shared errors are expressed in camera axes. Scalar frame depth error reused by all pixel rows.",
        confidence="log-depth variance = dev within-frame variance * (1+1/confidence)/2, uniform dev variance when absent. Confidence slope is assumed.",
        lidar="Fixed world chart. One normalized tangent row per occupied measured-return cell per event interval. Cell variance h²/12 + beam_sd²/min_corner_weight + beam_sd²/n. Stage 0 field fusion weights are relative to one beam observation. Student-t acts on the whitened cell mean.",
        field_model="Exact Track B integrate_rays and ReturnAnchors. Its inherited band, free-space weights, precision cap 200 and 0.25 grazing conventions apply only to field construction. Registration accepts every supported nonzero surface gradient.",
        startup="Last 100 ms of available raw force initializes a broad S² prior. First two physical scans supply the Stage 0 two-scan velocity likelihood once; remaining scans supply tangent rows.",
        imu_noise_floor=None,
        ray_model="First Track B positive-to-negative supported marching bracket, refined by bisection. Fixed first-estimate surface tangent and observed branch; no-return supplies no metric row.",
        solver="Householder QR in FP64, backtracking on Student-t objective, first-estimate linearization at marginalization. Computational budgets fixed before scoring.",
    )


def yaml_file(path):
    txt = path.read_text()
    return yaml.safe_load(txt.split("\n", 1)[1] if txt.startswith("%YAML") else txt)


def noise(name):
    if name == HNAME:
        a = yaml_file(HILTI / "camera_calibration/kalibr_imu_chain.yaml")["imu0"]
    else:
        a = yaml_file(Path("/home/asus/datasets/oxford_spires/calib/imu.yaml"))
    return np.array(
        [
            a[k]
            for k in (
                "gyroscope_noise_density",
                "accelerometer_noise_density",
                "gyroscope_random_walk",
                "accelerometer_random_walk",
            )
        ]
    )


def hilti_rig():
    c = yaml_file(HILTI / "camera_calibration/kalibr_imucam_chain.yaml")["cam1"]
    rect = np.eye(4)
    rect[:3, :3] = Rotation.from_euler("x", -45, degrees=True).as_matrix() @ np.diag(
        [-1.0, -1.0, 1.0]
    )
    ci = rect @ c["T_cam_imu"]
    bag = HILTI / "data/floor_6/2025-07-07/run_1/rosbag/rosbag.db3"
    with sqlite3.connect(f"file:{bag}?mode=ro", uri=True) as con:
        assert con.execute(
            "SELECT name FROM topics WHERE name LIKE '%imu%'"
        ).fetchall() == [("/imu/data_raw",)]
    t, a, g = load_hilti_imu(bag)
    return ci, dict(t=t, acc=a, gyr=g), c["timeshift_cam_imu"]


@lru_cache(None)
def packet(name):
    path = (
        RUN / "token-field-gate-m1/oq01_m1_data.tar"
        if name == "oq01"
        else EXTRA / (name + ".tar")
    )
    with tarfile.open(path) as tf:
        meta = json.load(tf.extractfile("manifest.json"))
    ids = meta["cam0"]
    return ids, np.array([meta["frames"][k]["timestamp"] for k in ids])


def observations(name, A):
    ids, t = packet(name)
    with np.load(ART / f"{name}_A{A}.npz") as f:
        v = f["poses_c2w"].astype(float)
        # Nearest proper rotation of each float32 cached matrix, once.
        u, _, vh = np.linalg.svd(v[:, :3, :3])
        v[:, :3, :3] = u @ vh
        K = f["Ks"]
        depth = f["depths"]
        conf = f["depth_confs"] if "depth_confs" in f else None
    ci, imu, shift = np.eye(4), None, 0.0
    if name == "oq01":
        ci, imu = load_oq01_calib()["T_ci"], load_oq01_imu()
    if name == HNAME:
        ci, imu, shift = hilti_rig()
    assert len(t) == len(v) and np.all(np.diff(t) > 0)
    return dict(
        ids=ids, t=t, vis=v, K=K, depth=depth, conf=conf, ci=ci, imu=imu, shift=shift
    )
