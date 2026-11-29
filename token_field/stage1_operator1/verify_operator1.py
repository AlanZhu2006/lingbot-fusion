"""CPU verification, including real packet identity and a pose-isolated OQ01 basin."""

import os

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    __package__ = "token_field.stage1_operator1"
if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
    raise RuntimeError('set CUDA_VISIBLE_DEVICES=""')
import json
import numpy as np
from token_field.stage0_implicit.oq01_io import (
    OQ01SpinReader,
    load_oq01_calib,
    load_oq01_gt_lidar,
    interp_se3,
)
from token_field.stage0_implicit.run_probes import _deskew_gt_rays
from token_field.stage0_implicit.scalar_field import SharedScalarField
from .assets import ART, OUT, RGB, noise, parameters, observations, packet
from .visual_factors import relative_pose, surface, depth_tangent, camera, pixels
from .preintegration import exp, log, integrate, Node
from .field import MetricField, firing_geometry, lidar_rows
from .replay import replay


def fd(fn, n, h=1e-4):
    return np.column_stack(
        [
            (fn(-2 * d) - 8 * fn(-d) + 8 * fn(d) - fn(2 * d)) / (12 * h)
            for d in np.eye(n) * h
        ]
    )


def nav_check(h):
    t = np.array([0.0, 0.004, 0.009, 0.017, 0.025, 0.041, 0.06, 0.079, 0.1])
    a = np.column_stack([1 + 2 * t, 0.5 - 7 * t, 9.7 + 3 * t])
    w = np.column_stack([t + 1, 2 * t - 0.2, -3 * t + 0.3])
    bias = np.array([0.003, 0.002, -0.001, 0.04, -0.02, 0.01])
    den = noise("oq01")

    def measurement(b):
        return integrate(t, a, w, 0.0, h, den, b)

    m = measurement(bias)

    def perturbed(b):
        v = measurement(bias + b)
        return np.r_[log(m.R.T @ v.R), v.v - m.v, v.p - m.p]

    berr = float(abs(fd(perturbed, 6) - m.J).max())
    i = Node(
        exp(np.array([0.12, -0.23, 0.05])),
        np.r_[
            np.zeros(3),
            [0.1, -0.05, 0.02],
            bias + [0.001, -0.003, 0.001, 0.03, 0.05, -0.02],
        ],
    )
    g = np.array([0.0, 0.2, -9.8])
    j = m.predict(i, g).plus(
        np.r_[
            [0.01, -0.02, 0.03],
            np.ones(3) * h**2 * 0.01,
            np.ones(3) * h * 0.02,
            np.ones(6) * 1e-7,
        ]
    )
    r, A, B, G = m.factor(i, j, g)
    J = np.column_stack([A, B, G])

    def obs(d):
        return m.factor(i.plus(d[:15]), j.plus(d[15:30]), g + d[30:])[0]

    D = fd(obs, 33, h=0.001)
    # The position columns can exceed 8e9 on the 50 µs slice. Evaluate
    # their affine central differences in extended precision to resolve a
    # sub-ULP absolute tolerance in the final FP64 comparison.
    for k in [3, 4, 5, 18, 19, 20]:
        delta = np.eye(33, dtype=np.longdouble)[k] / 32
        D[:, k] = (obs(delta) - obs(-delta)) * 16
    abs_err = np.max(abs(D - J), axis=0)
    rel = float(np.max(abs_err / np.maximum(1, np.max(abs(J), axis=0))))
    # Test the whitened residual in physically scaled perturbation coordinates
    # as well. Use column equilibration so one unit corresponds to a unit
    # innovation. Richardson FD uses larger steps for small SI perturbations.
    sc = 1 / np.maximum(1, np.max(abs(J), axis=0))
    E = fd(lambda d: obs(sc * d), 33, 0.02)
    eq = float(np.max(abs(E - J * sc)))
    physical = float(np.max(abs(np.linalg.solve(m.W, D - J))))
    return dict(
        seconds=h,
        white_column_relative=rel,
        white_equilibrated_absolute=eq,
        white_SI_absolute=float(abs_err.max()),
        physical_absolute=physical,
        bias_integration_absolute=berr,
        covariance_condition=float(np.linalg.cond(m.cov)),
        cholesky_min_diagonal=float(np.linalg.cholesky(m.cov).diagonal().min()),
        whitening_identity_absolute=float(
            abs(m.W[:9, :9] @ m.cov @ m.W[:9, :9].T - np.eye(9)).max()
        ),
    )


def visual_checks():
    rng = np.random.default_rng(101)

    def node():
        return Node(exp(rng.normal(0, 0.3, 3)), rng.normal(0, 0.2, 3))

    i, j = node(), node()
    ic = np.linalg.inv(load_oq01_calib()["T_ci"])
    eta = 0.4
    V = np.eye(4)
    V[:3, :3] = node().R
    V[:3, 3] = node().p
    r, A, B, H = relative_pose(i, j, eta, ic, V)
    f = lambda d: relative_pose(i.plus(d[:6]), j.plus(d[6:12]), eta + d[12], ic, V)[0]
    vis = float(abs(fd(f, 13) - np.column_stack([A, B, H])).max())
    q, c, n = rng.normal(size=(3, 9, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    surface_error = float(
        abs(
            fd(lambda d: surface(i.plus(d), q, c, n)[0], 6) - surface(i, q, c, n)[1]
        ).max()
    )
    # Actual ray marcher on sampled trilinear plane. Oblique camera rays and a lever.
    field = MetricField()
    cam = camera(i, ic)
    rays = np.array([[0.2, 0.1, 1.0], [-0.3, 0.2, 1.0]])
    norm = np.linalg.norm(rays, axis=1)
    rays /= norm[:, None]
    normal = -cam[:3, 2]
    target = cam[:3, 3] - normal * 2
    from token_field.stage0_implicit.scalar_field import _pack

    base = np.floor(target / field.h).astype(int)
    ijk = np.indices((17, 17, 17)).reshape(3, -1).T + base - 8
    fval = (ijk * field.h - target) @ normal
    for slab, g, addr in field._locations(_pack(ijk), create=True):
        slab[addr, 0] = fval[g]
        slab[addr, 1] = 1
    field._num_vertices = len(ijk)
    d = np.array([0.8, 1.4])

    def cast(p):
        T = camera(p, ic)
        return field.first(T[:3, 3], rays @ T[:3, :3].T)

    def depth(v):
        return np.log(cast(i.plus(v[:6])) / norm / d) - eta - v[-1]

    _, J, H, _ = depth_tangent(
        i, ic, rays, cast(i), np.tile(normal, (2, 1)), d, norm, eta
    )
    derr = float(abs(fd(depth, 7) - np.column_stack([J, H])).max())
    u = np.linspace(0.03, 0.98, len(q))
    y, o, R, A, B = firing_geometry(i, j, u, q, ic[:3, 3], True)
    K = np.cross(q, np.einsum("ni,nij->nj", n, R))
    L = np.column_stack(
        [
            np.einsum("ni,nij->nj", K, A),
            (1 - u[:, None]) * n,
            np.einsum("ni,nij->nj", K, B),
            u[:, None] * n,
        ]
    )

    def lidar(d):
        y, _ = firing_geometry(i.plus(d[:6]), j.plus(d[6:]), u, q, ic[:3, 3])
        return (y * n).sum(1)

    return dict(
        optical_pose=vis,
        surface_tangent=surface_error,
        axial_first_return_pose_scale=derr,
        two_endpoint_firing_tangent=float(abs(fd(lidar, 12) - L).max()),
    )


def basin():
    # Diagnostic uses scoring GT solely to hold pose and deskew constant.
    cal = load_oq01_calib()
    tg, G = load_oq01_gt_lidar(T_bl=cal["T_bl"])
    _, t = packet("oq01")
    k = 125
    reader = OQ01SpinReader()
    last = np.searchsorted(reader.index[:, 1], t[k], side="right") - 1
    T = interp_se3(tg, G, [t[k]])[0] @ np.linalg.inv(cal["T_cl"])
    with np.load(ART / "oq01_A8.npz") as a:
        depth = a["depths"][k]
        K = a["Ks"][k]
        confidence = a["depth_confs"][k]
    rays, norm, x, y = pixels(depth, K, 64, 36)
    dirs = rays @ T[:3, :3].T
    field = MetricField()
    archive = SharedScalarField()
    rng = np.random.default_rng(9)
    for spin in range(last - 4, last + 1):
        sp = reader.read_spin(spin, rings=8)
        o, d, r = _deskew_gt_rays(sp, tg, G)
        sel = (
            rng.choice(len(r), 12000, replace=False)
            if len(r) > 12000
            else np.arange(len(r))
        )
        field.insert(o[sel] + r[sel, None] * d[sel], o[sel])
        archive.integrate_rays(o[sel], d[sel], r[sel])
    reader.close()
    ro = archive.cast_rays(np.broadcast_to(T[:3, 3], dirs.shape), dirs)
    real = field.first(T[:3, 3], dirs)
    reference = field.cast_rays(np.broadcast_to(T[:3, 3], dirs.shape), dirs)
    native_three = field.first(T[:3, 3], dirs, 3)
    ok = np.isfinite(reference)
    assert np.array_equal(ok, np.isfinite(native_three)) and np.array_equal(
        ok, np.isfinite(real)
    )
    assert np.allclose(ro, reference, equal_nan=True, rtol=0, atol=1e-12)
    parity = dict(
        rays=len(ok),
        hits=int(ok.sum()),
        mask_mismatches=0,
        matched_bisections_max_abs_m=float(
            np.max(abs(reference[ok] - native_three[ok]))
        ),
        refined_max_abs_m=float(np.max(abs(reference[ok] - real[ok]))),
        reference_half_bin_m=field.h / 32,
    )
    result = {}
    for label, hit in [("audit_reproduction", ro), ("operator_field", real)]:
        ok = np.isfinite(hit)
        z = np.log(hit[ok] / norm[ok] / depth[y[ok], x[ok]])
        result[label] = dict(
            hits=int(ok.sum()),
            scales=[
                float(np.exp(np.log(s) + (z - np.log(s)).mean()))
                for s in (1, 100, 3720)
            ],
        )
    # Also exercise the actual 192-pixel factor, confidence mapping and
    # Student-t weight. This is a conditional one-IRLS-step diagnostic,
    # distinct from the audit's fixed-weight 2304-pixel Gaussian subproblem.
    from .event_graph_map import EventGraphMAP, Vector

    graph = EventGraphMAP(np.eye(4), field)
    graph.X[0] = Node(np.eye(3), np.zeros(3))

    graph.X[1] = Node(T[:3, :3], T[:3, 3])
    graph.X["eta"] = Vector(np.zeros(8))
    graph.depth_rows(1, "eta", depth, K, confidence)
    factor = graph.factors[-1]
    irls = []
    for initial in (1, 100, 3720):
        graph.X["eta"].x[0] = np.log(initial)
        residual, Js, _ = factor.evaluate(graph.X)
        col = Js[1][:, 0]
        irls.append(float(np.exp(np.log(initial) - (col @ residual) / (col @ col))))
    result["operator_field"]["actual_192_pixel_irls_scales"] = irls
    result["operator_field"]["actual_192_pixel_hits"] = len(col)
    return result, parity


def cell_test():
    from .event_graph_map import EventGraphMAP, LaserFactor
    from .assets import CFG
    from .field import associations

    f = MetricField()
    x, y = np.meshgrid(np.arange(-0.5, 0.5, 0.03), np.arange(-0.5, 0.5, 0.03))
    plane = np.column_stack([x.ravel(), y.ravel(), np.full(x.size, 2.07)])
    f.insert(plane, np.zeros_like(plane))
    q = np.array(
        [[0.04, 0.05, 2.09], [0.09, 0.08, 2.1], [0.13, 0.12, 2.08], [0.26, 0.07, 2.12]]
    )
    a = Node(np.eye(3), np.zeros(3))
    b = a.plus(np.zeros(6))
    u = np.linspace(0.1, 0.9, len(q))
    G = EventGraphMAP(np.eye(4), f)
    G.X = {0: a, 1: b}
    G.laser(0, 1, u, q, np.zeros(3))
    fac = G.factors[0]
    assert isinstance(fac, LaserFactor) and fac.keys == (0, 1)

    def raw(dx):
        return lidar_rows(fac.prior, a.plus(dx[:6]), b.plus(dx[6:]), u, q, np.zeros(3))[
            0
        ]

    rows = raw(np.zeros(12))
    assert len(rows) == 2
    errors = dict(
        jacobian=float(np.max(abs(fd(lambda x: raw(x)[:, -1], 12) - rows[:, :12])))
    )
    ix, groups, centers, normals, _ = associations(fac.prior, q)
    prec = fac.prior.eval_value_and_grad(centers)[3]
    expected = [
        np.mean((q[ix[groups == j]] - c) @ n)
        / np.sqrt(f.h**2 / 12 + CFG.range_sd_m**2 * (1 / p + 1 / sum(groups == j)))
        for j, (c, n, p) in enumerate(zip(centers, normals, prec))
    ]
    errors["cell_mean"] = float(max(abs(rows[:, -1] - expected)))
    r, Js, cost = fac.evaluate(G.X)
    errors["student_gradient"] = float(
        np.max(
            abs(
                fd(lambda x: fac.cost_at({0: a.plus(x[:6]), 1: b.plus(x[6:])}), 12)
                - 2 * r @ np.column_stack(Js)
            )
        )
    )
    shifted = b.plus(np.r_[np.zeros(3), 0.18, 0, 0.01])
    fac.rows(a, shifted)
    assert not np.array_equal(centers, fac.association[2])
    replacement = plane + [0.0, 0.0, 0.035]
    f.insert(replacement, np.zeros_like(replacement))
    errors["frozen_after_insert"] = float(np.max(abs(rows - raw(np.zeros(12)))))
    assert np.max(abs(rows - lidar_rows(f.snapshot(), a, b, u, q, np.zeros(3))[0])) > 0
    return errors


def qr_check():
    from .event_graph_map import EventGraphMAP, LinearPrior, Vector, assemble

    rng = np.random.default_rng(29)
    G = EventGraphMAP(np.eye(4), MetricField())
    G.X = {k: Vector(rng.normal(size=d)) for k, d in [("a", 5), ("b", 3), ("c", 4)]}
    M = rng.normal(size=(25, 13))
    G.factors = [LinearPrior(list(G.X), list(G.X.values()), M)]
    X = G.X.copy()
    G.marginalize(["a"])
    errors = []
    for _ in range(5):
        z = rng.normal(size=7)
        residual = M[:, 5:-1] @ z + M[:, -1]
        v = np.linalg.lstsq(M[:, :5], -residual, rcond=None)[0]
        new = dict(b=X["b"].plus(z[:3]), c=X["c"].plus(z[3:]))
        errors.append(
            abs(
                np.linalg.norm(M[:, :5] @ v + residual) ** 2
                - assemble(G.factors, list(new), new)[1]
            )
        )
    return float(max(errors))


def physical_batch_prefix():
    """Batch versus timestamp-ordered elimination of the identical linearized
    Hilti prefix, including calibrated IMU, shared camera errors and S² gravity.
    """
    from .event_graph_map import EventGraphMAP, LinearPrior, assemble

    name = "hilti_f6_run1"
    d = observations(name, 8)
    t = d["t"]
    imu = d["imu"]
    shift = d["shift"]
    f = imu["acc"][(imu["t"] <= t[0] + shift) & (imu["t"] >= t[0] + shift - 0.1)].mean(
        0
    )
    G = EventGraphMAP(d["ci"], MetricField(), f)
    for k in range(8):
        m = (
            integrate(
                imu["t"],
                imu["acc"],
                imu["gyr"],
                t[k - 1] + shift,
                t[k] + shift,
                noise(name),
            )
            if k
            else None
        )
        G.knot(k, t[k], m)
        V = np.linalg.inv(d["vis"][k - 1]) @ d["vis"][k] if k else None
        G.exposure(k, k, t[k], V, None, d["K"][k], None)
    keys = [j for k in range(8) for j in (k, ("scale_frame", k))] + ["g"]
    # Capture just these FEJ rows, holding every robust tangent weight fixed.
    matrices = []
    for factor in G.factors:
        M, _ = assemble([factor], factor.keys, G.X)
        matrices.append(LinearPrior(factor.keys, [G.X[key] for key in factor.keys], M))
    G.factors = matrices
    M, _ = assemble(G.factors, keys, G.X)

    def solve(M):
        R = np.linalg.qr(M, mode="r")
        n = M.shape[1] - 1
        return np.linalg.solve(R[:n, :n], -R[:n, n]), float(R[n:, n] @ R[n:, n])

    batch, cost = solve(M)
    for k in range(7):
        G.marginalize([k, ("scale_frame", k)])
    M, _ = assemble(G.factors, keys[-3:], G.X)
    incremental, cost2 = solve(M)
    return dict(
        max_absolute_boundary_step=float(
            abs(batch[-len(incremental) :] - incremental).max()
        ),
        relative_profiled_cost=float(abs(cost - cost2) / (1 + cost)),
    )


def verify():
    OUT.mkdir(exist_ok=True)
    nav = [nav_check(0.1), nav_check(49.83e-6)]
    vis = visual_checks()
    scale, parity = basin()
    cell = cell_test()
    identity = {}
    prefix = {}
    exited = {}
    for name in RGB:
        inputs = observations(name, 8)
        full, _ = replay(name, 8, inputs=inputs)
        short, _ = replay(name, 8, limit=17, inputs=inputs)
        expected = np.linalg.inv(inputs["vis"][0]) @ inputs["vis"]
        identity[name] = {}
        for stream in ["live", "map"]:
            T = full[stream]
            identity[name][stream] = dict(
                position_m=float(
                    np.linalg.norm(T[:, :3, 3] - expected[:, :3, 3], axis=1).max()
                ),
                rotation_entry=float(abs(T[:, :3, :3] - expected[:, :3, :3]).max()),
            )
        prefix[name] = float(abs(short["live"] - full["live"][:17]).max())
        with np.load(ART / f"{name}_A8.npz") as f:
            raw = f["poses_c2w"].astype(float)
        raw = np.linalg.inv(raw[0]) @ raw
        for stream in ["live", "map"]:
            identity[name][stream]["raw_cache_position_m"] = float(
                np.linalg.norm(full[stream][:, :3, 3] - raw[:, :3, 3], axis=1).max()
            )
            identity[name][stream]["raw_cache_rotation_entry"] = float(
                abs(full[stream][:, :3, :3] - raw[:, :3, :3]).max()
            )
    # Release a physical prefix, then replay it with additional camera,
    # raw IMU and LiDAR events. Require byte-identical immutable output.
    for name, A, ring in [("oq01", 1, 8), ("hilti_f6_run1", 8, 0)]:
        inputs = observations(name, A)
        early, _ = replay(name, A, ring, limit=10, inputs=inputs)
        later, _ = replay(name, A, ring, limit=13, inputs=inputs)
        prefix[name] = float(abs(early["live"] - later["live"][:10]).max())
        exited[name] = float(abs(early["map"][:2] - later["map"][:2]).max())
    qr = qr_check()
    batch = physical_batch_prefix()
    checks = dict(
        batch_prefix=max(batch.values()) < 1e-6,
        first_return_parity=parity["matched_bisections_max_abs_m"] < 1e-10
        and parity["refined_max_abs_m"] <= parity["reference_half_bin_m"] + 1e-10,
        cell_factor=max(cell.values()) < 1e-6,
        navigation=all(
            max(
                x[k]
                for k in (
                    "white_SI_absolute",
                    "white_column_relative",
                    "white_equilibrated_absolute",
                    "physical_absolute",
                    "bias_integration_absolute",
                    "whitening_identity_absolute",
                )
            )
            < 1e-6
            for x in nav
        ),
        visual_and_surface=max(vis.values()) < 1e-6,
        basin=all(35 <= s <= 37 for x in scale.values() for s in x["scales"]),
        identity=all(
            max(v.values()) < 1e-6 for x in identity.values() for v in x.values()
        ),
        conditional_irls=all(
            35 <= s <= 37
            for s in scale["operator_field"]["actual_192_pixel_irls_scales"]
        ),
        immutable_marginalized=max(exited.values()) == 0.0,
        immutable_prefix=max(prefix.values()) == 0.0,
        qr_offset_crossblocks=qr < 1e-9,
    )
    data = dict(
        passed=all(checks.values()),
        checks=checks,
        preintegration=nav,
        visual=vis,
        cold_start=scale,
        first_return_parity=parity,
        cell_factor=cell,
        rgb_identity=identity,
        prefix_replay=prefix,
        marginalized_prefix_replay=exited,
        physical_batch_prefix=batch,
        qr_profiled_cost_max_abs=qr,
        parameters=parameters(),
        calibrated_densities={k: noise(k).tolist() for k in ["oq01", "hilti_f6_run1"]},
        no_gates=dict(
            empty_stream_rows=0,
            mode_specific_estimator=False,
            eigen_cutoffs=False,
            raw_imu_only=True,
            scale_clipping=False,
            interval_rejection=False,
        ),
    )
    (OUT / "verify_operator1.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {k: v for k, v in data.items() if k not in ("parameters", "no_gates")},
            indent=2,
        ),
        flush=True,
    )
    if not data["passed"]:
        raise AssertionError(checks)
    return data


if __name__ == "__main__":
    verify()
