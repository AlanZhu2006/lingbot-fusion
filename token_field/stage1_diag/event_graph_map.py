"""Fixed-lag, conditional-on-map nonlinear least squares in square-root form."""

from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve_triangular
from .preintegration import Node, exp, right, skew
from .assets import CFG, development
from .visual_factors import camera, relative_pose, pixels, depth_tangent
from .field import lidar_rows, cell_sum, firing_geometry


@dataclass
class Vector:
    x: np.ndarray

    @property
    def dim(self):
        return len(self.x)

    def plus(self, d):
        return Vector(self.x + d)

    def local(self, other):
        return other.x - self.x

    def local_jac(self, other):
        return np.eye(self.dim)


class Factor:
    def __init__(self, keys, func, group=None):
        self.group = group
        self.keys = tuple(keys)
        self.func = func

    def cost_at(self, X):
        return self.evaluate(X)[2]

    def evaluate(self, X):
        return self.func(*(X[k] for k in self.keys))


def blocks(node, J):
    full = np.zeros((len(J), len(node.x) + 3))
    full[:, : J.shape[1]] = J
    return full[:, 6 * node.fixed_pose :]


def compress(A):
    return np.linalg.qr(A, mode="r") if len(A) > A.shape[1] else A


class LinearPrior(Factor):
    """Residual A boxminus(X,reference)+b, including the constant-only QR row."""

    def __init__(self, keys, refs, M):
        self.refs = refs
        self.M = M
        self.slices = slices(refs)
        super().__init__(keys, self.rows)

    def rows(self, *nodes):
        r = self.M[:, -1].copy()
        Js = []
        for ref, node, s in zip(self.refs, nodes, self.slices):
            J = self.M[:, s]
            r += J @ ref.local(node)
            Js.append(J @ ref.local_jac(node))
        if self.group == "vis" and getattr(self, "sd", None) is not None:
            r = r / self.sd
            Js = [J / self.sd for J in Js]
        return r, Js, r @ r


def slices(nodes):
    edges = np.cumsum([0] + [s.dim for s in nodes])
    return [slice(a, b) for a, b in zip(edges, edges[1:])]


def assemble(factors, keys, X, tags=None):
    sl = dict(zip(keys, slices([X[k] for k in keys])))
    width = sum(X[k].dim for k in keys)
    mats = []
    cost = 0.0
    for f in factors:
        r, Js, c = f.evaluate(X)
        cost += c
        if tags is not None:
            if f.group == "imu":
                tags.extend([0] * 9 + [1] * 6)
            else:
                tags.extend([{"lidar": 2, "vis": 3, None: -1}[f.group]] * len(r))
        M = np.zeros((len(r), width + 1))
        for k, J in zip(f.keys, Js):
            M[:, sl[k]] += J
        M[:, -1] = r
        mats.append(M)
    return np.row_stack(mats), cost


def gaussian(r, *J):
    return r, J, r @ r


def student(r, Js, group, sd=None):
    if sd is not None:
        r = r / sd
        Js = [J / sd for J in Js]
    sq = r @ r if group else r * r
    d = len(r) if group else 1
    w = np.sqrt((CFG.nu + d) / (CFG.nu + sq))
    W = w if group else w[:, None]
    return w * r, [W * J for J in Js], float((CFG.nu + d) * np.log1p(sq / CFG.nu).sum())


class LaserFactor(Factor):
    """Alternating registration. Each GN linearization refreshes matches and
    weights. Trial steps compare the same cells within that line search."""

    sd = None

    def __init__(self, keys, field, u, q, lever):
        super().__init__(keys, self.rows, "lidar")
        self.prior = field.snapshot()
        self.u, self.q, self.lever = u, q, lever
        self.association = None

    def rows(self, a, b):
        rows, self.association = lidar_rows(
            self.prior, a, b, self.u, self.q, self.lever
        )
        return student(
            rows[:, -1], [blocks(a, rows[:, :6]), blocks(b, rows[:, 6:12])], False, self.sd
        )

    def cost_at(self, X):
        a, b = (X[k] for k in self.keys)
        ix, g, centers, normals, scale = self.association
        y, _ = firing_geometry(a, b, self.u[ix], self.q[ix], self.lever)
        r = cell_sum(np.sum(normals[g] * (y - centers[g]), axis=1), g, scale)
        if self.sd is not None:
            r = r / self.sd
        return float((CFG.nu + 1) * np.log1p(r * r / CFG.nu).sum())


class EventGraphMAP:
    imu_sd = None
    visual_sd = None

    def __init__(self, T_ci, field, force_prior=None):
        self.ic = np.linalg.inv(T_ci)
        self.field = field
        self.X = {}
        self.factors = []
        self.cams = []
        self.nav = None
        self.last_cam = None
        self.live = {}
        self.mapped = {}
        self.live_eta = {}
        self.map_eta = {}
        self.nav_live = {}
        self.nav_map = {}
        self.count = dict(
            imu=0, visual_pose=0, scale_walk=0, lidar=0, depth=0, physical_returns=0
        )
        M, self.depth_sd, _ = development()
        self.Wpose = np.linalg.inv(np.linalg.cholesky(M[:6, :6] / 2))
        self.Wframe = np.linalg.inv(np.linalg.cholesky(M / 4))
        if force_prior is not None:
            self.X["g"] = Vector(np.zeros(2))
            self.g0 = (
                -CFG.gravity * T_ci[:3, :3] @ force_prior / np.linalg.norm(force_prior)
            )
            u = self.g0 / CFG.gravity
            first = np.eye(3)[np.argmin(abs(u))]
            e = np.cross(first, u)
            e /= np.linalg.norm(e)
            self.basis = np.column_stack([e, np.cross(u, e)])
            self.add_prior("g", np.eye(2) / CFG.gravity_tilt_prior_rad)
        self.imu_edges = {}
        self.imu_residuals = {}
        self.initial = T_ci
        self.last_time = None
        self.prefix = set()
        self.front = None

    def gravity(self, g):
        w = self.basis @ g.x
        R = exp(w)
        return R @ self.g0, -R @ skew(self.g0) @ right(w) @ self.basis

    def add_prior(self, k, W):
        self.factors.append(
            LinearPrior([k], [self.X[k]], np.column_stack([W, np.zeros(len(W))]))
        )

    def knot(self, k, t, pim=None, visual_seed=None):
        old = self.nav
        if old is None:
            tail = np.zeros(9 if "g" in self.X else 0)
            self.X[k] = Node(
                self.initial[:3, :3], np.r_[self.initial[:3, 3], tail], True
            )
            std = np.repeat(
                [CFG.initial_velocity_sd, CFG.initial_bg_sd, CFG.initial_ba_sd], 3
            )
            if len(tail):
                self.add_prior(k, np.diag(1 / std))
        elif pim is not None:
            self.X[k] = pim.predict(self.X[old], self.gravity(self.X["g"])[0])

            def inertial(a, b, g):
                gravity, D = self.gravity(g)
                r, A, B, G = pim.factor(a, b, gravity)
                if self.imu_sd is not None:
                    r = r / self.imu_sd
                    A, B, G = (J / self.imu_sd[:, None] for J in (A, B, G))
                return gaussian(r, blocks(a, A), blocks(b, B), G @ D)

            edge = Factor([old, k, "g"], inertial, "imu")
            self.imu_edges[edge] = (old, k)
            self.factors.append(edge)
            self.count["imu"] += 15
        else:
            V = visual_seed.copy()
            V[:3, 3] *= np.exp(self.X[self.last_cam[1]].x[0])
            T = camera(self.X[old], self.ic) @ V @ self.initial
            self.X[k] = Node(T[:3, :3], T[:3, 3])
        self.nav = k
        self.last_time = t

    def exposure(self, k, c, t, measurement, depth, K, conf):
        z = ("scale_frame", c)
        prev = self.last_cam
        eta = self.X[prev[1]].x[0] if prev else 0.0
        self.X[z] = Vector(np.r_[eta, np.zeros(7)])
        W = np.zeros((7, 8))
        W[:, 1:] = self.Wframe
        self.add_prior(z, W)
        self.factors[-1].group = "vis"
        if prev:
            pk, pz, pt = prev
            V = measurement
            # Shared errors at adjacent optical centers, transported into the
            # terminal axes for rotation and previous axes for translation.
            E0 = np.zeros((6, 8))
            E1 = E0.copy()
            E0[:3, 1:4] = -V[:3, :3].T
            E0[3:, 4:7] = -np.eye(3)
            E1[:3, 1:4] = np.eye(3)
            E1[3:, 4:7] = V[:3, :3]

            def visual(a, b, i, j):
                r, A, B, H = relative_pose(a, b, j.x[0], self.ic, V)
                E = E1.copy()
                E[:, 0] = H
                return student(
                    self.Wpose @ (r + E0 @ i.x + E1 @ j.x),
                    [
                        self.Wpose @ blocks(a, A),
                        self.Wpose @ blocks(b, B),
                        self.Wpose @ E0,
                        self.Wpose @ E,
                    ],
                    True, self.visual_sd,
                )

            self.factors.append(Factor([pk, k, pz, z], visual, "vis"))
            H = np.zeros((1, 8))
            H[0, 0] = 1 / (CFG.scale_walk_sd_per_sqrt_s * np.sqrt(t - pt))
            self.factors.append(
                Factor([pz, z], lambda i, j: gaussian(H @ (j.x - i.x), -H, H))
            )
            self.count["visual_pose"] += 6
            self.count["scale_walk"] += 1
        else:
            W = np.zeros((1, 8))
            W[0, 0] = 1 / CFG.initial_eta_sd
            self.add_prior(z, W)
        self.cams.append((c, k, z))
        self.last_cam = (k, z, t)
        if self.field.num_vertices and depth is not None:
            self.depth_rows(k, z, depth, K, conf)

    def depth_rows(self, k, z, depth, K, conf):
        a = self.X[k]
        T = camera(a, self.ic)
        ray, norm, x, y = pixels(depth, K, *CFG.pixel_grid)
        d = depth[y, x].astype(float)
        direction = ray @ T[:3, :3].T
        rho = self.field.first(T[:3, 3], direction)
        ix = np.flatnonzero(np.isfinite(rho) & (d > 0) & np.isfinite(d))
        pts = T[:3, 3] + rho[ix, None] * direction[ix]
        _, grad, sup, precision = self.field.eval_value_and_grad(pts)
        slope = np.sum(grad * direction[ix], axis=1)
        keep = sup & (slope < 0)
        ix, grad, precision = ix[keep], grad[keep], precision[keep]
        if not len(ix):
            return
        r, J, _, s = depth_tangent(
            a, self.ic, ray[ix], rho[ix], grad, d[ix], norm[ix], 0.0
        )
        var = self.depth_sd**2 * (
            1 if conf is None else 0.5 * (1 + 1 / conf[y[ix], x[ix]].astype(float))
        )
        var += (CFG.range_sd_m**2 / precision + self.field.h**2 / 12) / (
            rho[ix] * s
        ) ** 2
        w = 1 / np.sqrt(var)
        D = blocks(a, J) * w[:, None]
        Z = np.zeros((len(ix), 8))
        Z[:, 0] = -w
        Z[:, 7] = w
        b = w * r

        def depth_factor(p, e):
            return student(b + D @ a.local(p) + Z @ e.x, [D @ a.local_jac(p), Z], False, self.visual_sd)

        self.factors.append(Factor([k, z], depth_factor, "vis"))
        self.count["depth"] += len(ix)

    def laser(self, a, b, u, q, lever):
        self.factors.append(LaserFactor([a, b], self.field, u, q, lever))

    def record_departing(self, factors):
        for f in factors:
            if f in self.imu_edges:
                edge = self.imu_edges.pop(f)
                self.imu_residuals[edge] = f.evaluate(self.X)[0].copy()
            if isinstance(f, LaserFactor):
                self.count["lidar"] += len(f.association[2])

    def cache_camera_prefix(self, open_spins):
        """Temporary QR message for spin-rate solves. At each exposure the full
        camera window is relinearized. Keep all variables touched by an
        uncompleted spin (its firings may straddle this exposure).
        """
        spins = set(open_spins)
        self.prefix = {f for f in self.factors if not spins.intersection(f.keys)}
        suffix = [f for f in self.factors if f not in self.prefix]
        boundary = {k for f in suffix for k in f.keys}
        boundary.update(self.last_cam[:2])
        boundary.add("g")
        ordered = list(
            dict.fromkeys(k for f in self.factors if f in self.prefix for k in f.keys)
        )
        depart = [k for k in ordered if k not in boundary]
        keep = [k for k in ordered if k in boundary]
        if not keep:
            self.prefix = set()
            self.front = None
            return
        factors = [f for f in self.factors if f in self.prefix]
        M, _ = assemble(factors, depart + keep, self.X)
        n = sum(self.X[k].dim for k in depart)
        tail = np.linalg.qr(M, mode="r")[n:, n:]
        self.front = LinearPrior(keep, [self.X[k] for k in keep], tail)

    def optimize(self, spin_only=False):
        # The interior spin ordering prevents a camera edge from spanning a
        # dense sequence of spin states. Only camera endpoints and the newest
        # spin(s) remain after incremental QR condensation.
        factors = self.factors
        if spin_only and self.front is not None:
            factors = [self.front] + [f for f in self.factors if f not in self.prefix]
        keys = list(dict.fromkeys(k for f in factors for k in f.keys))
        for _ in range(CFG.iterations):
            M, cost = assemble(factors, keys, self.X)
            n = M.shape[1] - 1
            if not n:
                return
            R = np.linalg.qr(M, mode="r")
            dx = solve_triangular(R[:n, :n], -R[:n, -1], check_finite=False)
            if np.max(abs(dx)) < 1e-10:
                return
            ss = slices([self.X[k] for k in keys])
            alpha = 1.0
            while alpha >= 2**-20:
                trial = {k: self.X[k].plus(alpha * dx[s]) for k, s in zip(keys, ss)}
                with np.errstate(over="ignore", invalid="ignore"):
                    new = sum(f.cost_at(trial) for f in factors)
                if new <= cost + 1e-13 * (1 + cost):
                    self.X.update(trial)
                    break
                alpha *= 0.5
            else:
                return

    def marginalize(self, depart):
        gone = set(depart)
        used = [f for f in self.factors if gone.intersection(f.keys)]
        keep = list(dict.fromkeys(k for f in used for k in f.keys if k not in gone))
        if used:
            M, _ = assemble(used, list(depart) + keep, self.X)
            self.record_departing(used)
            n = sum(self.X[k].dim for k in depart)
            # Unpivoted Householder transforms only. First n rows define the
            # conditional mode of the eliminated variables. Trailing rows give
            # their profiled cost including its nonzero additive constant.
            tail = np.linalg.qr(M, mode="r")[n:, n:]
            self.factors = [f for f in self.factors if f not in used]
            if keep and len(tail):
                self.factors.append(LinearPrior(keep, [self.X[k] for k in keep], tail))
        for k in depart:
            del self.X[k]

    def navigation_output(self, k):
        if "g" not in self.X:
            return np.empty(0)
        return np.r_[
            self.X[k].v, self.X[k].bg, self.X[k].ba, self.gravity(self.X["g"])[0]
        ]

    def publish(self, items):
        for c, k, z in items:
            if c in self.live:
                raise ValueError("duplicate publication")
            self.live[c] = camera(self.X[k], self.ic).copy()
            self.live_eta[c] = self.X[z].x[0]
            self.nav_live[c] = self.navigation_output(k)

    def retire(self, flush=False):
        while self.cams and (flush or len(self.cams) > CFG.cameras_in_lag):
            c, k, z = self.cams.pop(0)
            self.mapped[c] = camera(self.X[k], self.ic).copy()
            self.map_eta[c] = self.X[z].x[0]
            self.nav_map[c] = self.navigation_output(k)
            if not flush:
                self.marginalize([k, z])
