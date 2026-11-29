"""Timestamp-release replay. The estimator never receives a scoring pose or valid mask."""

from time import perf_counter
import numpy as np
from token_field.stage0_implicit.oq01_io import OQ01SpinReader, load_oq01_calib
from token_field.stage0_implicit.initial_velocity import velocity_map
from .assets import CFG, observations, noise
from .preintegration import integrate
from .event_graph_map import EventGraphMAP
from .field import MetricField, firing_geometry


class SpinSource:
    def __init__(self, name, rings, burst, t):
        self.reader = OQ01SpinReader() if name == "oq01" else None
        self.rings = rings
        self.burst = (t[176], t[181]) if burst else (np.inf, np.inf)
        self.dropped = 0
        self.in_burst = 0
        self.il = load_oq01_calib()["T_il"] if self.reader else np.eye(4)

    def sample(self, spin):
        # Observation construction only: an empty beam mask has no raw rows.
        if not self.rings:
            return np.empty(0), np.empty((0, 3))
        sp = self.reader.read_spin(
            spin, rings=self.rings, r_min=CFG.near_m, r_max=CFG.far_m
        )
        firing = sp["t"]
        keep = (firing < self.burst[0]) | (firing > self.burst[1])
        self.dropped += int((~keep).sum())
        ids = np.flatnonzero(keep)
        if spin < 2:
            self.seed_raw = (
                firing[ids],
                sp["pts"][ids] @ self.il[:3, :3].T + self.il[:3, 3],
                sp["ring"][ids],
            )
        # Reproducible uniform sample without replacement; equal inclusion
        # probabilities within each acquired spin. One sample per observation.
        rng = np.random.default_rng(spin)
        ids = np.sort(
            rng.choice(ids, min(CFG.sampled_returns, len(ids)), replace=False)
        )
        ts = firing[ids]
        self.in_burst += np.count_nonzero((ts >= self.burst[0]) & (ts <= self.burst[1]))
        return ts, sp["pts"][ids] @ self.il[:3, :3].T + self.il[:3, 3]


def replay(name, A, rings=0, burst=False, limit=None, inputs=None):
    started = perf_counter()
    d = observations(name, A) if inputs is None else inputs
    t = d["t"]
    imu = d["imu"]
    src = SpinSource(name, rings, burst, t)
    cam = {v: i for i, v in enumerate(t)}
    spin = {}
    initial = []
    if src.reader:
        spin = {v: i for i, v in enumerate(src.reader.index[:, 1])}
        initial = [src.reader.index[0, 0]]
    events = np.unique([*initial, *cam, *spin])
    if limit:
        events = events[events <= t[limit - 1]]
    shift = d["shift"]
    force = None
    if imu is not None:
        end = events[0] + shift
        prefix = imu["acc"][(imu["t"] <= end) & (imu["t"] >= end - 0.1)]
        force = prefix.mean(0)
    field = MetricField()
    graph = EventGraphMAP(d["ci"], field, force)
    density = noise(name) if imu is not None else None
    chain = []
    spinposes = []
    stats = []
    release = []
    previous = None
    startup = []
    seed_first = None
    startup_origin = events[0]
    seed_velocity = None
    min_h = np.inf
    for n, now in enumerate(events):
        c = cam.get(now)
        s = spin.get(now)
        pim = None
        V = None
        if c is not None and c > 0:
            V = np.linalg.inv(d["vis"][c - 1]) @ d["vis"][c]
        if previous is not None and imu is not None:
            pim = integrate(
                imu["t"],
                imu["acc"],
                imu["gyr"],
                previous + shift,
                now + shift,
                density,
                np.r_[graph.X[graph.nav].bg, graph.X[graph.nav].ba],
            )
            min_h = min(min_h, pim.h)
        graph.knot(n, now, pim, V)
        if src.reader:
            chain.append((n, now))
        before = graph.count.copy()
        if c is not None:
            depth = d["depth"][c] if d["depth"] is not None else None
            conf = d["conf"][c] if d["conf"] is not None else None
            graph.exposure(n, c, now, V, depth, d["K"][c], conf)
        pieces = []
        if s is not None:
            ts, q = src.sample(s)
            assert not len(ts) or chain[0][1] <= ts.min() <= ts.max() <= now
            for i, ((a, t0), (b, t1)) in enumerate(zip(chain, chain[1:])):
                ix = (ts <= t1) & ((ts >= t0) if i == 0 else (ts > t0))
                if ix.any():
                    u = (ts[ix] - t0) / (t1 - t0)
                    local = q[ix]
                    pieces.append((a, b, u, local))
            if s == 1 and startup and pieces:
                # At arrival of spin two, initialize with the two-spin physical
                # likelihood evaluated on the complete observed scan pair.
                def seed_points(raw, a, b):
                    ts, q, ring = raw
                    u = (ts - events[a]) / (events[b] - events[a])
                    y, _ = firing_geometry(graph.X[a], graph.X[b], u, q, src.il[:3, 3])
                    return y, ts - startup_origin, ring

                x0, t0, r0 = seed_points(seed_first, 0, 1)
                x1, t1, _ = seed_points(src.seed_raw, 1, n)
                seed_velocity, cov = velocity_map(
                    x0,
                    t0,
                    r0,
                    x1,
                    t1,
                    CFG.range_sd_m,
                    np.eye(3) * CFG.initial_velocity_sd**2,
                )
                for key in (0, 1, n):
                    node = graph.X[key]
                    # Replace the state, preserving all prior references.
                    x = node.x.copy()
                    x[:3] += seed_velocity * (events[key] - startup_origin)
                    x[3:6] += seed_velocity
                    graph.X[key] = type(node)(node.R, x, node.fixed_pose)
                # The two raw scans supply ONE startup measurement. Replace
                # the original velocity prior by that same prior conditioned
                # on the scan pair. Neither scan adds a tangent residual.
                graph.factors = [f for f in graph.factors if f.keys != (0,)]
                W = np.zeros((9, 9))
                W[:3, :3] = np.linalg.inv(np.linalg.cholesky(cov))
                W[3:, 3:] = np.diag(
                    1 / np.repeat([CFG.initial_bg_sd, CFG.initial_ba_sd], 3)
                )
                graph.add_prior(0, W)
                for a, b, u, local in startup:
                    y, o = firing_geometry(
                        graph.X[a], graph.X[b], u, local, src.il[:3, 3]
                    )
                    field.insert(y, o)
            for a, b, u, local in pieces if s > 1 else []:
                graph.laser(a, b, u, local, src.il[:3, 3])
            graph.count["physical_returns"] += len(ts)
        graph.optimize(spin_only=c is None)
        if s is not None:
            if s == 0 and pieces:
                seed_first = src.seed_raw
                startup = pieces
            # Hold physical returns until all departing factors have consumed
            # the old map. Surviving camera-to-spin edges retain a sparse snapshot.
            additions = [
                firing_geometry(graph.X[a], graph.X[b], u, q, src.il[:3, 3])
                for a, b, u, q in (pieces if s else [])
            ]
            spinposes.append(np.r_[graph.X[n].R.ravel(), graph.X[n].p])
            for a, t0 in chain[:-1] if s else []:
                if t0 not in cam:
                    graph.marginalize([a])
            if s == 1 and 0 in graph.X:
                graph.marginalize([0])
            for y, o in additions:
                field.insert(y, o)
            chain = [(n, now)]
        if c is not None:
            if c == A - 1:
                graph.publish(graph.cams)
                release.extend([now] * len(graph.cams))
            elif c >= A:
                graph.publish([graph.cams[-1]])
                release.append(now)
            graph.retire()
            if src.reader:
                graph.cache_camera_prefix([a for a, ts in chain if ts not in cam])
            stats.append(
                [
                    graph.count[key] - before[key]
                    for key in ["visual_pose", "depth", "scale_walk"]
                ]
            )
        previous = now
    if previous not in cam:
        graph.optimize()
    graph.record_departing(graph.factors)
    graph.retire(flush=True)
    if src.reader:
        src.reader.close()
    ids = sorted(graph.live)
    exit_times = np.array(
        [
            t[c + CFG.cameras_in_lag]
            if c + CFG.cameras_in_lag < len(ids)
            else events[-1]
            for c in ids
        ]
    )
    result = dict(
        map_release_t=exit_times,
        t=t[ids],
        cam0_id=np.array(d["ids"])[ids],
        release_t=np.array(release),
        live=np.stack([graph.live[c] for c in ids]),
        map=np.stack([graph.mapped[c] for c in ids]),
        live_eta=np.array([graph.live_eta[c] for c in ids]),
        map_eta=np.array([graph.map_eta[c] for c in ids]),
        camera_factor_rows=np.array(stats),
        spin_end=np.array(sorted(spin)[: len(spinposes)]),
        spin_body_R_flat_p=np.array(spinposes),
    )
    # Immutable output gauge, available when the first camera batch releases.
    # It also handles OQ01's physical spin pre-roll before the first exposure.
    chart = np.linalg.inv(result["live"][0])
    result["camera0_from_initial_chart"] = chart
    for key in ("live", "map"):
        result[key] = chart @ result[key]
        nav = np.stack(
            [(graph.nav_live if key == "live" else graph.nav_map)[c] for c in ids]
        )
        if nav.shape[1]:
            nav[:, :3] = nav[:, :3] @ chart[:3, :3].T
            nav[:, 9:] = nav[:, 9:] @ chart[:3, :3].T
        result[key + "_v_bg_ba_g"] = nav
    if len(spinposes):
        raw = result["spin_body_R_flat_p"]
        raw[:, :9] = (chart[:3, :3] @ raw[:, :9].reshape(-1, 3, 3)).reshape(-1, 9)
        raw[:, 9:] = raw[:, 9:] @ chart[:3, :3].T + chart[:3, 3]
    edges = sorted(graph.imu_residuals)
    imu_rows = np.array([graph.imu_residuals[e] for e in edges]).reshape(-1, 15)
    assert len(edges) * 15 == graph.count["imu"]
    result["imu_edge_times"] = events[np.array(edges, dtype=int).reshape(-1, 2)]
    result["imu_whitened"] = imu_rows
    imu_fit = {}
    if len(edges):
        for k, sl in [
            ("navigation9", slice(0, 9)),
            ("bias6", slice(9, 15)),
            ("all15", slice(None)),
        ]:
            residual = imu_rows[:, sl]
            ratios = np.mean(residual**2, axis=1)
            imu_fit[k] = dict(
                chi2=float(np.sum(residual**2)),
                dof=residual.size,
                chi2_per_dof=float(ratios.mean()),
                median=float(np.median(ratios)),
                p95=float(np.quantile(ratios, 0.95)),
                maximum=float(ratios.max()),
            )
    summary = dict(
        imu_postfit=imu_fit,
        elapsed_s=perf_counter() - started,
        knots=len(events),
        spins=len(spinposes),
        exposures=len(ids),
        raw_imu_samples=0 if imu is None else len(imu["t"]),
        clock_shift_s=shift,
        imu_densities=None if density is None else density.tolist(),
        T_ci=d["ci"].tolist(),
        min_imu_interval_s=None if not np.isfinite(min_h) else min_h,
        startup_delay_s=release[0] - t[0],
        factor_rows=graph.count,
        field_vertices=int(field.num_vertices),
        excluded_raw_firings=src.dropped,
        inserted_burst_firings=int(src.in_burst),
        burst_interval_s=list(src.burst) if burst else None,
        velocity_initializer_m_s=None
        if seed_velocity is None
        else seed_velocity.tolist(),
    )
    return result, summary
