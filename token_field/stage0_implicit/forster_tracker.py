"""Continuous-time bias-aware Forster IMU + growing SharedScalarField tracker (zero eigenvalue gates)."""

import numpy as np

from .return_anchors import ReturnAnchors
from .initial_velocity import velocity_map
from token_field.stage0_lingbot_v2.math_utils import so3_exp, so3_log


def _skew(v):
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def _right_log_jacobian(w):
    theta = np.linalg.norm(w)
    W = _skew(w)
    # Taylor continuation of (1 - x*cot(x))/theta^2 at zero.
    k = (1/12 + theta**2/720 if theta < 1e-4 else
         (1 - (theta/2) / np.tan(theta/2)) / theta**2)
    return np.eye(3) + 0.5 * W + k * (W @ W)


class BiasAwareForsterTracker:
    """15-state continuous-time inertial state (R, p, v, b_g, b_a) + SharedScalarField registration.

    Per-firing IMU deskew and a two-scan velocity likelihood seed the map.
    Each observed return cell supplies a position centroid and the field's
    analytic gradient supplies a surface normal. Student-t registration in
    the marginal pose chart conditions the full velocity and bias state.
    """

    def __init__(self, field, T_il, imu_dict, *, g_world=(0.0, 0.0, -9.81)):
        self.field = field
        self.anchors = ReturnAnchors(field)
        self.T_il = np.asarray(T_il, dtype=np.float64)  # LiDAR -> IMU
        self.R_il = self.T_il[:3, :3]
        self.t_il = self.T_il[:3, 3]
        self.T_li = np.linalg.inv(self.T_il)
        self.imu_t = imu_dict["t"]
        self.imu_acc = imu_dict["acc"]
        self.imu_gyr = imu_dict["gyr"]
        self.g = np.asarray(g_world, dtype=np.float64)

        # IMU pose in world, world velocity and body-frame biases: (R_wi, p_wi, v_w, bg, ba)
        self.R = np.eye(3, dtype=np.float64)
        self.p = np.zeros(3, dtype=np.float64)
        self.v = np.zeros(3, dtype=np.float64)
        self.bg = np.zeros(3, dtype=np.float64)
        self.ba = np.zeros(3, dtype=np.float64)
        self.P = None
        self.t_cur = None

        # Continuous-time driving noise densities retained from the original tracker.
        self.sigma_g = 0.005       # rad / s / sqrt(Hz)
        self.sigma_a = 0.05        # m / s^2 / sqrt(Hz)
        self.sigma_bg = 1e-4       # rad / s^2 / sqrt(Hz)
        self.sigma_ba = 1e-3       # m / s^3 / sqrt(Hz)

    def init_from_pose(self, T_wl0, t0, v_init=None, bg_init=None, ba_init=None):
        """Initialize at world-to-LiDAR frame T_wl0 (no GT leak during tracking: can be identity!)."""
        T_wi = T_wl0 @ self.T_li
        self.R = T_wi[:3, :3].copy()
        self.p = T_wi[:3, 3].copy()
        self.v = np.zeros(3, dtype=np.float64) if v_init is None else np.asarray(v_init, dtype=np.float64).copy()
        if bg_init is not None:
            self.bg = np.asarray(bg_init, dtype=np.float64).copy()
        if ba_init is not None:
            self.ba = np.asarray(ba_init, dtype=np.float64).copy()
        # Frame 0 defines the pose gauge. Velocity and power-on offsets
        # are uncertain initial conditions, independent of random-walk densities.
        # Isotropic one-sigma priors: 3 m/s, 0.05 rad/s and 1 m/s^2.
        self.P = np.diag(np.repeat([0., 0., 3.**2, 0.05**2, 1.**2], 3))
        self._startup = (self.R.copy(), self.p.copy(), self.v.copy(), self.P.copy(), float(t0))
        self._first_spin = None
        self.t_cur = float(t0)

    def current_T_wl(self):
        T_wi = np.eye(4, dtype=np.float64)
        T_wi[:3, :3] = self.R
        T_wi[:3, 3] = self.p
        return T_wi @ self.T_il

    def _propagate_segment(self, t0, t1):
        """Midpoint IMU integration from t0 to t1 returning trajectory samples + linearized F, Q."""
        i0 = max(0, int(np.searchsorted(self.imu_t, t0)) - 1)
        i1 = min(len(self.imu_t) - 1, int(np.searchsorted(self.imu_t, t1, side="right")) - 1)
        sl = slice(i0, i1 + 1)
        ts_raw = self.imu_t[sl]
        inner = ts_raw[(ts_raw > t0) & (ts_raw < t1)]
        ts = np.r_[t0, inner, t1]
        acc = np.column_stack([np.interp(ts, ts_raw, self.imu_acc[sl, c]) for c in range(3)])
        gyr = np.column_stack([np.interp(ts, ts_raw, self.imu_gyr[sl, c]) for c in range(3)])

        R, p, v = self.R.copy(), self.p.copy(), self.v.copy()
        R_hist = [R.copy()]
        p_hist = [p.copy()]
        F = np.eye(15, dtype=np.float64)
        Q = np.zeros((15, 15), dtype=np.float64)
        rotvec = (0.5 * (gyr[1:] + gyr[:-1]) - self.bg) * np.diff(ts)[:, None]
        step_R = so3_exp(rotvec)
        half_R = so3_exp(0.5 * rotvec)
        for k in range(len(ts) - 1):
            dt = ts[k + 1] - ts[k]
            if dt <= 0.0:
                R_hist.append(R.copy())
                p_hist.append(p.copy())
                continue
            a = 0.5 * (acc[k] + acc[k + 1]) - self.ba
            dR = step_R[k]
            R_mid = R @ half_R[k]
            a_w = R_mid @ a + self.g
            p = p + v * dt + 0.5 * a_w * (dt * dt)
            v = v + a_w * dt
            R = R @ dR
            R_hist.append(R.copy())
            p_hist.append(p.copy())

            Fk = np.eye(15, dtype=np.float64)
            Fk[0:3, 0:3] = dR.T
            Fk[0:3, 9:12] = -np.eye(3) * dt
            Fk[3:6, 6:9] = np.eye(3) * dt
            Fk[6:9, 0:3] = -R_mid @ _skew(a) * dt
            Fk[6:9, 12:15] = -R_mid * dt
            Fk[3:6, 0:3] = Fk[6:9, 0:3] * (0.5 * dt)
            Fk[3:6, 12:15] = Fk[6:9, 12:15] * (0.5 * dt)
            F = Fk @ F

            Qk = np.zeros((15, 15), dtype=np.float64)
            Qk[0:3, 0:3] = np.eye(3) * (self.sigma_g ** 2) * dt
            Qk[6:9, 6:9] = np.eye(3) * (self.sigma_a ** 2) * dt
            Qk[3:6, 3:6] = np.eye(3) * (self.sigma_a ** 2) * (dt ** 3) / 3.0
            Qk[3:6, 6:9] = Qk[6:9, 3:6] = np.eye(3) * self.sigma_a**2 * dt**2 / 2
            Qk[9:12, 9:12] = np.eye(3) * (self.sigma_bg ** 2) * dt
            Qk[12:15, 12:15] = np.eye(3) * (self.sigma_ba ** 2) * dt
            Q = Fk @ Q @ Fk.T + Qk

        P_pred = F @ self.P @ F.T + Q
        return dict(
            ts=ts,
            R_hist=np.asarray(R_hist),
            p_hist=np.asarray(p_hist),
            R_end=R,
            p_end=p,
            v_end=v,
            P_pred=P_pred,
        )

    def _deskew_to_end(self, spin, prop):
        """Transform every firing point into the scan-end IMU frame using continuous-time IMU propagation."""
        ts = prop["ts"]
        R_h = prop["R_hist"]
        p_h = prop["p_hist"]
        R_end, p_end = prop["R_end"], prop["p_end"]
        pt_t, firing = np.unique(spin["t"], return_inverse=True)
        idx = np.clip(np.searchsorted(ts, pt_t) - 1, 0, len(ts) - 2)
        u = np.clip((pt_t - ts[idx]) / np.maximum(ts[idx + 1] - ts[idx], 1e-12), 0.0, 1.0)
        # Interpolate each unique firing time on SO(3).
        dw = so3_log(R_h[:-1].transpose(0, 2, 1) @ R_h[1:])[idx]
        R_t = R_h[idx] @ so3_exp(dw * u[:, None])
        p_t = p_h[idx] + (p_h[idx + 1] - p_h[idx]) * u[:, None]

        # LiDAR local -> IMU local at firing time -> world -> scan-end IMU frame
        p_imu = spin["pts"] @ self.R_il.T + self.t_il[None]
        p_world = np.einsum("nij,nj->ni", R_t[firing], p_imu) + p_t[firing]
        p_end_imu = np.einsum("ij,nj->ni", R_end.T, p_world - p_end[None])
        origins_world = R_t @ self.t_il + p_t
        origins_end = (origins_world - p_end) @ R_end
        return p_end_imu, origins_end[firing]

    def step_spin(self, spin, *, max_reg_pts=1500, n_gn=4, sigma_surf=0.05, nu=4.0, integrate=True):
        """Publish one causal pose after inertial propagation and a field-based MAP update."""
        if self.t_cur is None:
            self.init_from_pose(np.eye(4), spin["start"])
        t_end = spin["end"]
        prop = self._propagate_segment(self.t_cur, t_end)
        p_end_imu, origins_end = self._deskew_to_end(spin, prop)
        # At the first publication there is only one scan. On arrival of
        # scan two, condition the initial velocity on their firing geometry.
        # Build the two-scan seed once with this posterior. Published poses
        # are immutable, and neither scan is reused as a registration factor.
        bootstrap = self._startup is not None
        if bootstrap and self._first_spin is None:
            self._first_spin = spin
            self._integrate_first = integrate
        elif bootstrap:
            R0, p0, v0, P0, t0 = self._startup
            first = self._first_spin
            first_endpoints = self._first_endpoints
            second_endpoints = p_end_imu @ prop["R_end"].T + prop["p_end"]
            rings = first.get("ring")
            if rings is None:
                rings = np.zeros(len(first_endpoints), dtype=int)
            v_delta, v_cov = velocity_map(first_endpoints, first["t"] - t0, rings,
                                         second_endpoints, spin["t"] - t0,
                                         sigma_surf, P0[6:9, 6:9])
            self.R, self.p, self.v, self.P, self.t_cur = R0, p0, v0 + v_delta, P0.copy(), t0
            self.P[6:9, 6:9] = v_cov
            seeded = self._propagate_segment(t0, first["end"])
            pts, origins = self._deskew_to_end(first, seeded)
            if self._integrate_first:
                self._integrate(pts, origins, seeded["R_end"], seeded["p_end"])
            self.R, self.p, self.v, self.P, self.t_cur = (
                seeded["R_end"], seeded["p_end"], seeded["v_end"], seeded["P_pred"], first["end"])
            self._startup = self._first_spin = self._first_endpoints = None
            prop = self._propagate_segment(self.t_cur, t_end)
            p_end_imu, origins_end = self._deskew_to_end(spin, prop)

        R_prior, p_prior, v_prior = prop["R_end"], prop["p_end"], prop["v_end"]
        P_prior = prop["P_pred"]

        map_R_prior, map_p_prior = R_prior, p_prior
        S = P_prior[:6, :6]
        cross = P_prior[:, :6]
        R, p = map_R_prior.copy(), map_p_prior.copy()
        nav_step = np.zeros(15)
        self.P = P_prior

        # Subsample points uniformly across the 360-deg scan for crisp CPU speed
        if len(p_end_imu) > max_reg_pts:
            sel = np.linspace(0, len(p_end_imu) - 1, max_reg_pts, dtype=int)
            q_imu = p_end_imu[sel]
        else:
            q_imu = p_end_imu

        # Optimize the 6D marginal measurement, then condition all 15 states.
        if self.field.num_vertices > 0 and not bootstrap:
            H_prior = np.linalg.inv(S)
            H = H_prior.copy()
            for _ in range(n_gn):
                y_w = q_imu @ R.T + p[None]
                y_ok, q_ok, n_hat, res = self._surface_residual(y_w, q_imu)
                if not len(res):
                    break

                # Spatial whitening: divide each point's weight by voxel multiplicity so dense
                # correlated beams in one voxel count as ~1 independent surface patch!
                vox = np.floor(y_ok / self.field.h).astype(np.int64)
                vkeys = ((vox[:, 0] + (1 << 19)) << 40) | ((vox[:, 1] + (1 << 19)) << 20) | (vox[:, 2] + (1 << 19))
                _, inv_idx, counts = np.unique(vkeys, return_inverse=True, return_counts=True)
                w_spatial = 1.0 / counts[inv_idx].astype(np.float64)

                # Student-t (nu=4) robust IRLS weight (derived from likelihood, not a hard cutoff!)
                w_t = (nu + 1.0) / (nu + (res / sigma_surf) ** 2)
                w_eff = (w_spatial * w_t) / (sigma_surf ** 2)

                # Jacobian of r = n^T (R q + p) wrt right-perturbed (dtheta in so(3), dp in R^3):
                # dr/dp = n^T,  dr/dtheta = -n^T R [q]_x = (q x (R^T n))^T
                n_body = n_hat @ R  # (M, 3)
                J_rot = np.cross(q_ok, n_body)
                J_pose = np.hstack((J_rot, n_hat))  # (M, 6)

                H_field_6 = (J_pose * w_eff[:, None]).T @ J_pose
                g_field_6 = J_pose.T @ (w_eff * res)

                dx_err = np.r_[so3_log(map_R_prior.T @ R), p - map_p_prior]
                # Right Jacobian inverse of Log for a right orientation step.
                prior_J = np.eye(6)
                prior_J[:3, :3] = _right_log_jacobian(dx_err[:3])
                H = prior_J.T @ H_prior @ prior_J + H_field_6
                step = -np.linalg.solve(H, prior_J.T @ H_prior @ dx_err + g_field_6)
                R = R @ so3_exp(step[:3])
                p = p + step[3:]
                if np.linalg.norm(step) < 1e-5:
                    break
            dx_rel = np.r_[so3_log(map_R_prior.T @ R), p - map_p_prior]
            gain = np.linalg.solve(S, cross.T).T
            nav_step = gain @ dx_rel
            to_log = np.eye(6)
            to_log[:3, :3] = _right_log_jacobian(dx_rel[:3])
            C_rel = to_log @ np.linalg.solve(H, to_log.T)
            self.P = P_prior - gain @ (S - C_rel) @ gain.T
            reset = np.eye(15)
            reset[:3, :3] = np.linalg.inv(_right_log_jacobian(nav_step[:3]))
            self.P = reset @ self.P @ reset.T
            self.P = 0.5 * (self.P + self.P.T)

        self.R = R_prior @ so3_exp(nav_step[:3])
        self.p = p_prior + nav_step[3:6]
        self.v = v_prior + nav_step[6:9]
        self.bg = self.bg + nav_step[9:12]
        self.ba = self.ba + nav_step[12:15]
        self.t_cur = t_end

        # Integrate deskewed 360-deg rays into the SharedScalarField
        if self._startup is not None:
            self._first_endpoints = p_end_imu @ R.T + p
        elif integrate:
            self._integrate(p_end_imu, origins_end, R, p)
        return self.current_T_wl()

    def _surface_residual(self, y_w, q_imu):
        # A projective ray field has a nonzero, incidence-dependent
        # level at an actual return. Condition on a measured surface
        # point in this cell. The shared field supplies its tangent;
        # the nuisance offset cancels in the point-to-plane residual.
        centers, assigned = self.anchors.centers(y_w)
        _, grad, sup, _ = self.field.eval_value_and_grad(centers)
        gn = np.linalg.norm(grad, axis=1)
        ok = sup & (gn > 0.)
        y_ok = y_w[assigned][ok]
        q_ok = q_imu[assigned][ok]
        n_hat = grad[ok] / gn[ok, None]
        res = np.einsum("ij,ij->i", y_ok - centers[ok], n_hat)
        return y_ok, q_ok, n_hat, res

    def _integrate(self, p_end_imu, origins_end, R, p):
        pts_w = p_end_imu @ R.T + p[None]
        orig_w = origins_end @ R.T + p
        vec = pts_w - orig_w
        rng = np.linalg.norm(vec, axis=1)
        ok = (rng >= 0.7) & (rng <= 30.0)
        if ok.any():
            dirs = vec[ok] / rng[ok, None]
            indices = np.flatnonzero(ok)
            selected = np.linspace(0, len(indices)-1, min(len(indices), 2500), dtype=int)
            self.field.integrate_rays(orig_w[ok][selected], dirs[selected], rng[ok][selected])
            self.anchors.add(pts_w[indices[selected]])

