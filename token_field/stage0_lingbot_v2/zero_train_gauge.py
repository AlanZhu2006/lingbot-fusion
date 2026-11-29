"""Zero-training Operator-1 physical gauge (LiDAR + multi-interval VIO) & SO(3) complementary update."""

import numpy as np

from .math_utils import so3_angle_deg, so3_exp, so3_log, trajectory_metrics


def causal_lidar_gauge(
    poses_c2w,
    depths_pred,
    sparse_depths,
    lidar_valid,
    *,
    c0=16.0,
    decay_max=0.75,
):
    """Causal precision-weighted log-scale filter from sparse LiDAR hits (zero if-else).

    Returns:
      - live_poses: immutable online incremental odometry p_t = p_{t-1} + sigma_t (c_t - c_{t-1})
      - map_poses:  versioned common-scale map p_{i|T} = p_0 + sigma_T (c_i - c_0)
      - sigmas:     per-frame causal metric scale sigma_t
    """
    poses = np.asarray(poses_c2w, dtype=np.float64)
    n = len(poses)
    N_acc, D_acc = 0.0, 0.0
    sigmas = np.ones(n, dtype=np.float64)
    for t in range(n):
        z_obs = np.asarray(sparse_depths[t], dtype=np.float64)
        z_can = np.asarray(depths_pred[t], dtype=np.float64)
        lv = float(lidar_valid[t])
        hit = (z_obs > 1e-3) & np.isfinite(z_obs) & (z_can > 1e-4) & np.isfinite(z_can) & (lv > 0.5)
        cnt = int(hit.sum())
        if cnt > 0:
            med = float(np.median(np.log(z_obs[hit]) - np.log(z_can[hit])))
            w = decay_max * cnt / (cnt + c0)
            N_acc = (1.0 - w) * N_acc + w * med
            D_acc = (1.0 - w) * D_acc + w
        s_t = N_acc / max(D_acc, 1e-8) if D_acc > 1e-8 else 0.0
        sigmas[t] = float(np.exp(np.clip(s_t, -6.0, 6.0)))

    # 1) Immutable live incremental stream (zero scale-jump teleport!)
    live = poses.copy()
    c = poses[:, :3, 3]
    p_live = np.zeros_like(c)
    p_live[0] = c[0]
    for t in range(1, n):
        p_live[t] = p_live[t - 1] + sigmas[t] * (c[t] - c[t - 1])
    live[:, :3, 3] = p_live

    # 2) Versioned common-scale map using final causal scale sigma_T
    mapped = poses.copy()
    mapped[:, :3, 3] = c[0] + sigmas[-1] * (c - c[0])
    return dict(live_poses=live, map_poses=mapped, sigmas=sigmas, final_sigma=float(sigmas[-1]))


def multi_interval_vio_scale(
    poses_c2w,
    imu_rotvec,
    imu_acc_v,
    imu_acc_p,
    imu_dt_log1p,
    imu_valid,
    *,
    lever_arm=(0.0, 0.0, 0.0),
    lag=3,
    g0=9.81,
):
    """Mean-centered multi-interval VIO double-difference scale estimator (zero singular 4x4).

    Chains `lag` consecutive Forster intervals into macro-intervals to suppress camera-center jitter
    while analytically eliminating unknown gravity via mean centering.
    Reports forward LS, inverse regression (EIV-free under visual noise), and geometric-mean Deming scale.
    """
    poses = np.asarray(poses_c2w, dtype=np.float64)
    R = poses[:, :3, :3]
    c = poses[:, :3, 3]
    ell = np.asarray(lever_arm, dtype=np.float64)
    dt = np.expm1(np.asarray(imu_dt_log1p, dtype=np.float64).reshape(-1))
    dv = np.asarray(imu_acc_v, dtype=np.float64) * (g0 * dt[:, None])
    dp = np.asarray(imu_acc_p, dtype=np.float64) * (0.5 * g0 * (dt[:, None] ** 2))
    dR = so3_exp(np.asarray(imu_rotvec, dtype=np.float64))
    valid = np.asarray(imu_valid, dtype=np.float64).reshape(-1) > 0.5
    n = len(poses)

    def chain_interval(i0, i1):
        """Chain Forster preintegrations from frame i0 to frame i1."""
        H = 0.0
        R_acc = np.eye(3, dtype=np.float64)
        dv_acc = np.zeros(3, dtype=np.float64)
        dp_acc = np.zeros(3, dtype=np.float64)
        for k in range(i0 + 1, i1 + 1):
            if not valid[k] or dt[k] < 1e-4 or dt[k] > 3.0:
                return None
            h_k = dt[k]
            dp_acc = dp_acc + dv_acc * h_k + R_acc @ dp[k]
            dv_acc = dv_acc + R_acc @ dv[k]
            R_acc = R_acc @ dR[k]
            H += h_k
        return H, dv_acc, dp_acc

    X_list, Y_list = [], []
    step = max(1, int(lag))
    for i in range(0, n - 2 * step):
        seg1 = chain_interval(i, i + step)
        seg2 = chain_interval(i + step, i + 2 * step)
        if seg1 is None or seg2 is None:
            continue
        h1, dv1, dp1 = seg1
        h2, dv2, dp2 = seg2
        q = 0.5 * (h1 + h2)
        if q < 1e-3:
            continue
        D_c = ((c[i + 2 * step] - c[i + step]) / h2 - (c[i + step] - c[i]) / h1) / q
        Rl0, Rl1, Rl2 = R[i] @ ell, R[i + step] @ ell, R[i + 2 * step] @ ell
        D_Rl = ((Rl2 - Rl1) / h2 - (Rl1 - Rl0) / h1) / q
        Y_i = (R[i] @ (dv1 - dp1 / h1) + R[i + step] @ (dp2 / h2)) / q - D_Rl
        X_list.append(D_c)
        Y_list.append(Y_i)

    if len(X_list) < 3:
        return dict(valid=False, n_triples=len(X_list), sigma_fwd=1.0, sigma_inv=1.0, sigma_deming=1.0)
    X = np.asarray(X_list, dtype=np.float64)
    Y = np.asarray(Y_list, dtype=np.float64)
    Xc = X - X.mean(0, keepdims=True)
    Yc = Y - Y.mean(0, keepdims=True)
    xx = float((Xc * Xc).sum())
    yy = float((Yc * Yc).sum())
    xy = float((Xc * Yc).sum())
    if xx < 1e-12 or yy < 1e-12 or xy <= 0.0:
        return dict(
            valid=False,
            n_triples=len(X_list),
            sigma_fwd=1.0,
            sigma_inv=1.0,
            sigma_deming=1.0,
            corr=float(xy / max(np.sqrt(xx * yy), 1e-12)),
        )
    sigma_fwd = xy / xx
    sigma_inv = yy / xy
    sigma_deming = float(np.sqrt(sigma_fwd * sigma_inv))
    corr = float(xy / np.sqrt(xx * yy))
    res_rms = float(np.sqrt(np.mean((sigma_deming * Xc - Yc) ** 2)))
    exc_rms = float(np.sqrt(np.mean((sigma_deming * Xc) ** 2)))
    return dict(
        valid=True,
        n_triples=int(len(X_list)),
        lag=step,
        sigma_fwd=float(sigma_fwd),
        sigma_inv=float(sigma_inv),
        sigma_deming=sigma_deming,
        corr=corr,
        excitation_rms=exc_rms,
        residual_rms=res_rms,
        snr=float(exc_rms / max(res_rms, 1e-6)),
    )


def so3_complementary_fusion(poses_c2w, imu_rotvec, imu_valid, *, alpha=0.80):
    """Exact Lie-group SO(3) complementary rotation update (bit-for-bit identity at imu_valid=0).

    R_t^fused = R_t^vis @ exp(alpha_t * log((R_t^vis)^T (R_{t-1}^fused @ dR_t^imu)))
    """
    poses = np.asarray(poses_c2w, dtype=np.float64).copy()
    R_vis = poses[:, :3, :3]
    dR_imu = so3_exp(np.asarray(imu_rotvec, dtype=np.float64))
    valid = np.asarray(imu_valid, dtype=np.float64).reshape(-1)
    R_out = R_vis.copy()
    for t in range(1, len(poses)):
        a_t = float(alpha) * float(np.clip(valid[t], 0.0, 1.0))
        if a_t == 0.0:
            R_out[t] = R_vis[t]
            continue
        R_prop = R_out[t - 1] @ dR_imu[t]
        e_rot = so3_log(R_vis[t].T @ R_prop)
        R_out[t] = R_vis[t] @ so3_exp(a_t * e_rot)
    poses[:, :3, :3] = R_out
    return poses


def evaluate_turn_errors(poses_c2w, truth_c2w, turn_thresh_deg=5.0):
    rel_gt = np.linalg.inv(truth_c2w[:-1]) @ truth_c2w[1:]
    rel_est = np.linalg.inv(poses_c2w[:-1]) @ poses_c2w[1:]
    turn_mask = so3_angle_deg(rel_gt[:, :3, :3]) > turn_thresh_deg
    err_deg = so3_angle_deg(rel_gt[:, :3, :3].transpose(0, 2, 1) @ rel_est[:, :3, :3])
    return dict(
        all_mean_deg=float(err_deg.mean()),
        all_median_deg=float(np.median(err_deg)),
        turn_count=int(turn_mask.sum()),
        turn_mean_deg=float(err_deg[turn_mask].mean()) if turn_mask.any() else None,
        turn_median_deg=float(np.median(err_deg[turn_mask])) if turn_mask.any() else None,
    )
