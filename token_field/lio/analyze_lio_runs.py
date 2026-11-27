"""Validate the native records, score OQ01 and rank weak scan windows. CPU NumPy/SciPy."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp

from stage_rings import ROOT, RUN, RINGS, sha

# Reuse the reference metric implementation without creating caches in long_sequence.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "long_sequence"))
from poses import matrices
from trajectory_metrics import trajectory_metrics

BASE = ROOT / "runs/long-oxford"
FIELDS = [("scan_id", "<u4"), ("lidar_end_time", "<f8"),
          *((k, "<f8", (7,)) for k in ("T_pred_imu", "T_pred_lidar", "T_post_imu", "T_post_lidar")),
          *((k, "<f8", (6, 6)) for k in ("P_pred_6x6", "P_post_6x6", "H_lio_6x6")),
          ("effct_feat_num", "<u4"), ("res_mean_last", "<f8"), ("ieks_iters", "<u4"),
          ("P_pred_vel_diag", "<f8", (3,)), ("q_linearization_imu", "<f8", (4,))]
DTYPE = np.dtype(FIELDS)
LEVELS = [1, 5, 10, 50, 95]


def pct(x):
    return dict(zip((f"p{i}" for i in LEVELS), np.percentile(x, LEVELS, axis=0).tolist()))


def rms(x):
    return float(np.sqrt(np.mean(x**2)))


def lengths(x):
    return np.linalg.norm(x, axis=-1)


def quat_delta(a, b):
    return (Rotation.from_quat(a).inv() * Rotation.from_quat(b)).magnitude()


def git(*args, path=ROOT):
    return subprocess.check_output(["git", "-c", f"safe.directory={path}", "-C", path, *args], text=True).strip()


def score(poses, raw):
    t = poses[:, 0]
    ix = np.searchsorted(raw[:, 0], t).clip(1, len(raw) - 1)
    mask = (t >= raw[0, 0]) & (t <= raw[-1, 0]) & (raw[ix, 0] - raw[ix-1, 0] < .25)
    query = t[mask]
    rb = Slerp(raw[:, 0], Rotation.from_quat(raw[:, 4:8]))(query)
    pos = np.column_stack([np.interp(query, raw[:, 0], v) for v in raw[:, 1:4].T])
    bl = np.diag([-1., -1., 1.])
    truth = np.tile(np.eye(4), (len(pos), 1, 1))
    truth[:, :3, :3] = rb.as_matrix() @ bl
    y = truth[:, :3, 3] = pos + rb.apply([0, 0, .124])
    dist = np.r_[0., lengths(np.diff(y, axis=0)).cumsum()]
    all_est = matrices(poses)
    est = all_est[mask]
    out = trajectory_metrics(all_est, mask, truth, dist)
    x = est[:, :3, 3]
    u, _, vt = np.linalg.svd((x - x.mean(0)).T @ (y - y.mean(0)))
    rot = vt.T @ np.diag([1., 1., np.linalg.det(vt.T @ u.T)]) @ u.T
    error = lengths((x - x.mean(0)) @ rot.T + y.mean(0) - y)
    np.testing.assert_allclose(out["ate_m"], rms(error), rtol=1e-12)
    first = truth[0] @ np.linalg.inv(est[0]) @ est
    drift = lengths(first[:, :3, 3] - y)
    ids = poses[mask, -1].astype(int)
    out.update(scored=len(ids), excluded_scan_ids=poses[~mask, -1].astype(int).tolist(),
               length_m=dist[-1], ate_median_m=np.median(error), ate_max_m=error.max(),
               ate_max_scan_id=int(ids[error.argmax()]), max_first_aligned_drift_m=drift.max(),
               max_first_aligned_drift_scan_id=int(ids[drift.argmax()]),
               end_deg=float(np.rad2deg(Rotation.from_matrix(truth[-1,:3,:3].T @ first[-1,:3,:3]).magnitude())),
               **{f"rpe{k}_pairs": int((dist + k <= dist[-1]).sum()) for k in [10, 50]})
    out["first_drift_crossings"] = {}
    for threshold in (1, 5, 10, 20):
        crossing = np.flatnonzero(drift > threshold)
        out["first_drift_crossings"][f"{threshold}m"] = (
            dict(scan_id=int(ids[crossing[0]]), lidar_end_time=query[crossing[0]],
                 error_m=drift[crossing[0]]) if crossing.size else None)
    return out, dict(tls_scan_ids=ids, tls_time=query, ate_error_m=error, first_aligned_drift_m=drift)


def compare(a, b):
    np.testing.assert_equal(a[:, -1], b[:, -1])
    dt = np.abs(a[:, 0] - b[:, 0])
    dp = lengths(a[:, 1:4] - b[:, 1:4])
    dq = np.minimum(lengths(a[:, 4:8] - b[:, 4:8]), lengths(a[:, 4:8] + b[:, 4:8]))
    da = np.rad2deg(quat_delta(a[:, 4:8], b[:, 4:8]))
    df = np.abs(a[:, 8] - b[:, 8])
    return dict(rows=len(dt), timestamp_max_s=dt.max(), timestamps_equal=int((dt == 0).sum()),
                translation_max_m=dp.max(), translation_rms_m=rms(dp), translation_median_m=np.median(dp),
                rotation_max_deg=da.max(), quaternion_min_sign_l2_max=dq.max(),
                quaternion_max_abs_component=np.max(abs(a[:, 4:8] - b[:, 4:8])),
                feature_count_equal=int((df == 0).sum()), feature_count_max_delta=int(df.max()),
                first_feature_mismatch_id=int(a[np.argmax(df != 0), -1]) if df.any() else None,
                rows_all_fields_identical=int(np.all(a == b, axis=1).sum()),
                strict_pose_feature_parity=bool(np.all(dt == 0) and dp.max() < 1e-6 and
                                                dq.max() < 1e-6 and not df.any()))


def spectrum(matrix):
    eig, vec = np.linalg.eigh(matrix)
    assert np.isfinite(eig).all() and eig.min() > 0
    cond = eig[:, -1] / eig[:, 0]
    return eig, vec, dict(eigenvalues_ascending=pct(eig), minimum=pct(eig[:, 0]),
                          condition=pct(cond), max_condition=cond.max(), global_min=eig.min())


def weak_windows(ids, t, eig, vectors, S, t0):
    # All contiguous ten-scan windows. Greedily retain lowest mean lambda_min,
    # disallowing shared scans. Eigenvector sign is arbitrary.
    n = 10
    avg = np.convolve(eig[:, 0], np.ones(n)/n, "valid")
    occupied = np.zeros(len(t), bool)
    intervals = []
    for i in np.argsort(avg, kind="stable"):
        j = i + n
        if occupied[i:j].any() or ids[j-1] - ids[i] != n-1:
            continue
        occupied[i:j] = True
        k = i + eig[i:j, 0].argmin()
        direction = S[k] @ vectors[k, :, 0]
        intervals.append(dict(ids=[int(ids[i]), int(ids[j-1])], absolute_s=[t[i], t[j-1]],
                              from_first_input_s=[t[i]-t0, t[j-1]-t0], mean_lambda_min=avg[i],
                              minimum=eig[k, 0], weakest_scan=int(ids[k]),
                              weakest_1sigma_delta_m_rad=direction.tolist()))
        if len(intervals) == 10:
            break
    return intervals


def right_jacobian(v):
    theta = lengths(v)
    a = np.zeros((len(v), 3, 3))
    a[:, 0, 1], a[:, 0, 2], a[:, 1, 2] = -v[:, 2], v[:, 1], -v[:, 0]
    a -= a.transpose(0, 2, 1).copy()
    j = np.broadcast_to(np.eye(3), a.shape).copy()
    # IKFoM MTK::tolerance<double>() = 1e-11.
    active = theta >= 1e-11
    h = a[active]
    th = theta[active, None, None]
    j[active] -= (1 - np.cos(th)) / th**2 * h
    j[active] += (1 - np.sinc(th / np.pi)) / th**2 * (h @ h)
    return j


def analyze(name, meta, raw, reference):
    out = RUN / name
    poses = np.loadtxt(out / "poses.txt")
    side = out / "lio_sidecar.bin"
    assert side.stat().st_size == len(poses) * DTYPE.itemsize
    b = np.fromfile(side, DTYPE)
    ids, t = b["scan_id"].astype(int), b["lidar_end_time"]
    np.testing.assert_array_equal(ids, poses[:, -1])
    np.testing.assert_array_equal(t, poses[:, 0])
    assert np.all(np.diff(ids) > 0) and np.all(np.diff(t) > 0)
    for field in DTYPE.names:
        assert np.isfinite(b[field]).all(), field
    for field in ("T_pred_imu", "T_pred_lidar", "T_post_imu", "T_post_lidar", "q_linearization_imu"):
        np.testing.assert_allclose(lengths(b[field][:, -4:]), 1., rtol=0, atol=1e-10)
    np.testing.assert_array_equal(b["T_post_lidar"], poses[:, 1:8])
    np.testing.assert_array_equal(b["effct_feat_num"], poses[:, 8])
    np.testing.assert_array_equal(b["res_mean_last"], poses[:, 9])
    cfg = yaml.safe_load((RUN / "inputs" / name / "fast.yaml").read_text())["mapping"]
    for tag in ("pred", "post"):
        imu, lid = b[f"T_{tag}_imu"], b[f"T_{tag}_lidar"]
        r = Rotation.from_quat(imu[:, 3:])
        np.testing.assert_allclose(lid[:, :3], imu[:, :3] + r.apply(cfg["extrinsic_T"]), atol=5e-12, rtol=0)
        np.testing.assert_allclose(Rotation.from_quat(lid[:, 3:]).as_matrix(),
                                   r.as_matrix() @ np.reshape(cfg["extrinsic_R"], (3, 3)), atol=1e-8, rtol=0)
    assert (b["effct_feat_num"] > 0).all() and np.all((b["ieks_iters"] >= 1) & (b["ieks_iters"] <= 5))
    P, post, H = (b[k] for k in ("P_pred_6x6", "P_post_6x6", "H_lio_6x6"))
    np.testing.assert_allclose(post[:, :3, :3].trace(axis1=1, axis2=2), poses[:, 10], rtol=1e-14)
    # Keep original binary matrices intact. Factor their symmetric parts to remove
    # the floating-point antisymmetric residue in the upstream covariance update.
    def sym(a):
        return (a + a.transpose(0, 2, 1)) * .5
    S = np.linalg.cholesky(sym(P))
    np.linalg.cholesky(sym(post))
    hx = sym(H)
    np.testing.assert_allclose(H[:, :3, :3].trace(axis1=1, axis2=2)*.001, b["effct_feat_num"], rtol=1e-6)
    spectra = {}
    series = dict(scan_id=ids, lidar_end_time=t)
    for label, block in (("translation", hx[:, :3, :3]), ("rotation", hx[:, 3:, 3:]),
                         ("prior_scaled", S.transpose(0, 2, 1) @ hx @ S)):
        eig, vectors, spectra[label] = spectrum(block)
        series[label + "_eig"] = eig
    t0 = np.loadtxt(RUN / "inputs" / name / "scan_index.txt", max_rows=1)[0]
    intervals = weak_windows(ids, t, eig, vectors, S, t0)
    # Requested spectrum uses raw P^- with H from the final pre-step tangent.
    # Compute the frame-matched result separately using the filter's own chart map.
    dx = (Rotation.from_quat(b["T_pred_imu"][:, 3:]).inv() *
          Rotation.from_quat(b["q_linearization_imu"])).as_rotvec()
    SJ = S.copy()
    SJ[:, 3:, :] = right_jacobian(dx) @ S[:, 3:, :]
    transported, _, spectra["prior_scaled_transported"] = spectrum(SJ.transpose(0, 2, 1) @ hx @ SJ)
    series["prior_scaled_transported_eig"] = transported
    innovations = {}
    for frame in ("imu", "lidar"):
        a, z = b["T_pred_" + frame], b["T_post_" + frame]
        for key, values in (("translation_m", lengths(z[:, :3]-a[:, :3])),
                            ("rotation_deg", np.rad2deg(quat_delta(a[:, 3:], z[:, 3:])))):
            label = frame + "_" + key
            series["innovation_" + label] = values
            innovations[label] = dict(percentiles=pct(values), rms=rms(values), max=values.max(),
                                      max_scan_id=int(ids[values.argmax()]))
    accuracy, errors = score(poses, raw)
    np.savez_compressed(out / "per_scan_metrics.npz", **series, **errors)
    idx = np.loadtxt(RUN / "inputs" / name / "scan_index.txt")
    audit = np.genfromtxt(RUN / "inputs" / name / "scan_audit.csv", delimiter=",", names=True)
    stride = meta["export_strides"][name]
    files = sorted((out / "deskew").glob("*.bin"))
    np.testing.assert_equal([int(f.stem) for f in files], ids[::stride])
    sizes = np.array([f.stat().st_size for f in files])
    np.testing.assert_equal(sizes, 16*audit["deskew_points_expected"][ids[::stride]])
    missing = np.setdiff1d(np.arange(len(idx)), ids)
    clock_delta = t-reference[:, 0] if np.array_equal(ids, reference[:,-1]) else None
    return dict(accuracy=accuracy, propagated_to_updated=innovations, spectra=spectra,
                top10_weak_windows=intervals, poses=len(b), emitted_id_range=ids[[0,-1]].tolist(),
                missing_input_ids=missing.tolist(), end_time_range_s=t[[0,-1]].tolist(),
                max_abs_time_delta_from_history_s=None if clock_delta is None else abs(clock_delta).max(),
                max_abs_time_delta_from_kept_raw_end_s=abs(t - idx[ids, 1]).max(),
                end_time_from_spin_header_s=pct(t-idx[ids, 0]), max_inter_scan_dt_s=np.diff(t).max(),
                retained_first_last_point_s=[idx[0,0] + audit["first_kept_offset_s"][0],
                                             idx[-1,0] + audit["last_kept_offset_s"][-1]],
                held_first_last_point_s=None if name == "ring64" else
                    [idx[0,0] + audit["first_held_offset_s"][0], idx[-1,0] + audit["last_held_offset_s"][-1]],
                feature_count=pct(b["effct_feat_num"]), min_features=int(b["effct_feat_num"].min()),
                iteration_histogram=dict(zip(*[x.tolist() for x in np.unique(b["ieks_iters"], return_counts=True)])),
                residual_mean_abs_m=pct(b["res_mean_last"]), max_P_pred_asymmetry=abs(P-sym(P)).max()*2,
                max_P_post_asymmetry=abs(post-sym(post)).max()*2,
                max_H_asymmetry=abs(H-sym(H)).max()*2, min_P_pred_eigenvalue=np.linalg.eigvalsh(sym(P)).min(),
                min_P_post_eigenvalue=np.linalg.eigvalsh(sym(post)).min(),
                P_pred_position_variances_m2=pct(P.diagonal(axis1=1, axis2=2)[:, :3]),
                P_pred_attitude_variances_rad2=pct(P.diagonal(axis1=1, axis2=2)[:, 3:]),
                P_pred_vel_variance_pct=pct(b["P_pred_vel_diag"]), deskew_files=len(files),
                deskew_bytes=int(sizes.sum()), deskew_stride=stride, sidecar_sha256=sha(side))


CONVENTIONS = {
    "poses": "T_WI and T_WL map IMU and LiDAR coordinates into the local FAST-LIO world. p_WL=p_WI+R_WI t_IL; R_WL=R_WI R_IL. Layout xyz [m], quaternion xyzw. GT world is a separate TLS frame.",
    "state": "23-DOF delta: [0:3] additive world p, [3:6] IMU-right attitude rad (R+=R Exp(delta)), [6:9] right extrinsic R_IL, [9:12] additive extrinsic t_IL in I, [12:15] world velocity, [15:18] gyro bias, [18:21] accelerometer bias, [21:23] gravity S2 tangent.",
    "prior": "Exact marginal (principal block) P^-[:6,:6] after Process/last predict to lidar_end_time before scan matching. Ordering [world m, IMU-right rad] includes cross covariance. P_post is after final accepted step/reset, in the posterior tangent. Velocity diagnostic is diagonal P^-[12:15,12:15] in (m/s)^2.",
    "jacobian": "One row [n_W, p_I cross R_WI^T n_W, p_L cross (R_IL^T R_WI^T n_W), R_WI^T n_W]; last six are zero for these fixed extrinsics. h=-signed point-to-plane distance. H_lio is the pose principal block h6^T h6/0.001, evaluated at the final callback BEFORE its correction. It excludes the prior. Raw translational and rotational diagonal blocks hold the other coordinates fixed.",
    "equations": "F = h_x padded with zero columns to 23, R=0.001 I (variance, m^2). At each valid call P_i=J_i P^- J_i^T, d_i=J_i (x_i boxminus x^-). For m>=23 the code inverts 0.001 P_i^-1+F^T F. K=(P_i^-1+F^T F/0.001)^-1 F^T/0.001. For m<23 it uses P_i F^T (F P_i F^T+R)^-1. Step=K h+(KF-I)d_i; x_next=x_i boxplus step.",
    "resets": "SO3 block J_i=J_r(log(R_pred^T R_i))=A(delta)^T=I-(1-cos t)/t^2 [delta]x+(1-sin(t)/t)/t^2 [delta]x^2 (identity below MTK tolerance). Covariance resets from saved P^- each iteration. At termination J_f uses the accepted step on SO3; P^+=J_f (I-KF) P_i J_f^T via L_ and the first 12 columns of K_x. Euclidean blocks identity; S2 prior transport uses Nx(x_i) Mx(x^-,dx_grav); final source uses Nx(x_next) Mx(x^-,dx_grav) with the prior-to-iterate gravity displacement, not the last gravity correction.",
    "prior_scaled": "Requested raw eig(S^T H_lio S) with S lower Cholesky of symmetric P^- block; equivalently H v=lambda (P^-)^-1 v in the chosen coordinate arrays. H and P^- have different attitude linearization points. Also saved prior_scaled_transported using J_i S at the final callback for chart-matched eigenvalues.",
    "iterations": "ieks_iters counts all h_share_model callbacks, including an invalid callback. Loop starts at -1 and max_iteration=4 permits five calls. Scratch H is cleared on each callback; zero features denotes an invalid final callback.",
    "layout": "Headerless packed little-endian records; matrices row-major; no alignment padding. Deskew float32 xyzi is in scan-end LiDAR coordinates. Scan ID is zero-based input ordinal. Export stride counts emitted poses.",
    "timestamps": "Replay supplies the original spin-start header and retained point offsets. sync_packages normally uses the last preprocessed point curvature (ms)/1000 to compute lidar_end_time. Sparse ring masks can therefore move the end timestamp. Inputs 0,1,2 initialize the first scan, IMU, and map respectively. Per-spin held counts and first/last held offsets are in inputs/<stream>/scan_audit.csv. stage_rings.held_returns retrieves every omitted physical ring ID and absolute timestamp for a scan from the source binary.",
    "metrics": "Score at actual emitted lidar_end_time after interpolating unique TLS base samples (linear xyz, quaternion SLERP, no extrapolation, brackets <0.25 s), then compose gate1a T_base_lidar=diag(-1,-1,1,1) with z translation +0.124 m. ATE is position error after determinant +1 unscaled rigid Umeyama. RPE is RMSE of relative SE3 error, every valid start to first scored sample >=10/50 m along TLS polyline. End/max drift use full first-pose alignment. Innovations give translation norm and geodesic angle separately. Weak intervals are 10-scan windows ranked by mean smallest raw prior-scaled eigenvalue with greedy non-overlap. One-sigma axes are S times the unit whitened eigenvector, in [world m, IMU-right rad], sign arbitrary.",
}


def main():
    meta = json.loads((RUN / "inputs/staging.json").read_text())
    hist = np.loadtxt(BASE / "rate10/fast/poses.txt")
    raw = np.loadtxt(BASE / "raw/gt-tum.txt")
    raw = raw[np.unique(raw[:, 0], return_index=True)[1]]
    summary = dict(sequence="OQ01", conventions=CONVENTIONS, sidecar_fields=DTYPE.descr,
                   sidecar_record_bytes=DTYPE.itemsize, staging=meta,
                   percentile_levels=LEVELS, sources=dict(gt_sha256=sha(BASE / "raw/gt-tum.txt"),
                   historical_poses_sha256=sha(BASE / "rate10/fast/poses.txt"),
                   upstream_commit=git("rev-parse", "HEAD", path=ROOT / "third_party/FAST_LIO"),
                   ikdtree_commit=git("rev-parse", "HEAD", path=ROOT / "third_party/FAST_LIO/include/ikd-Tree"),
                   image_id=subprocess.check_output(["docker","image","inspect","--format","{{.Id}}","ros:noetic-perception"],text=True).strip(),
                   instrumented_binary_sha256=sha(RUN / "catkin/devel/lib/fast_lio/fastlio_mapping"),
                   control_binary_sha256=sha(BASE / "catkin/devel/lib/fast_lio/fastlio_mapping")))
    summary["runs"] = {k: analyze(k, meta, raw, hist) for k in RINGS}
    current = np.loadtxt(RUN / "ring64/poses.txt")
    controls = {n: np.loadtxt(RUN / n / "poses.txt") for n in ("control1", "control2")}
    summary["parity"] = dict(instrumented_vs_history=compare(current, hist),
                             control1_vs_control2=compare(*controls.values()), historical_accuracy=score(hist, raw)[0])
    for n, a in controls.items():
        summary["parity"][n+"_vs_history"] = compare(a, hist)
        summary["parity"]["instrumented_vs_"+n] = compare(current, a)
        summary["parity"][n+"_accuracy"] = score(a, raw)[0]
    summary["parity"]["control_protocol"] = (
        "Two runs of the identical archived executable under the same CPU-only ROS image and "
        "3-CPU quota with identical full-ring inputs and stride 999999 for control deskews. "
        "The instrumented run uses the same estimator configuration and stride 18 for deskews. "
        "MP_PROC_NUM=3, and ikd-Tree starts a background rebuild thread. The controls measure "
        "repeat variation; the exact cause of any individual difference is unassigned.")
    summary["parity"]["instrumented_minus_history"] = {
        k: summary["runs"]["ring64"]["accuracy"][k] - summary["parity"]["historical_accuracy"][k]
        for k in ("ate_m", "rpe10_m", "rpe10_deg", "rpe50_m", "rpe50_deg", "end_m")}
    manifest = ROOT / "reports/token-surface/manifest.json"
    files = json.loads(manifest.read_text())["files"]
    assert len(files) == 40 and all(sha(ROOT / p) == h for p, h in files.items())
    assert sha(manifest) == "34dcb82ada51043be829918a5669c2301de66f82e4afddbdf3704940153cb7ab"
    assert not git("diff", "HEAD")
    summary["hygiene"] = dict(git_diff_HEAD_empty=True, verified_manifest_entries=len(files),
                              manifest_sha256=sha(manifest))
    path = RUN / "lio_benchmark_summary.json"
    path.with_suffix(".tmp").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
