"""Execute Stage 0 Track B CPU Falsification Probes (Synthetic + Real OQ01 10 Hz + False-Loop Killer)."""

import json
from pathlib import Path
import time

import numpy as np

from token_field.stage0_lingbot_v2.math_utils import ray_stats, so3_exp, trajectory_metrics
from .forster_tracker import BiasAwareForsterTracker
from .full_ray_mixture import full_ray_log_bayes_factor
from .oq01_io import OQ01SpinReader, interp_se3, load_oq01_calib, load_oq01_gt_lidar, load_oq01_imu
from .scalar_field import SharedScalarField

OUT_PATH = Path("/home/asus/Research/revisit-geometry/runs/stage0-implicit-cpu/report.json")


def probe0_synthetic_geometry():
    """Verify grazing-angle plane recovery (0/45/70 deg) and thin two-sided wall separation (0.30 m)."""
    out = {}
    rng = np.random.default_rng(1701)
    # 1) Tilted planes at 0, 45, 70 degrees incidence
    for deg in (0, 45, 70):
        field = SharedScalarField(h=0.20)
        th = np.deg2rad(deg)
        # Plane passing through z=4.0 with normal (-sin(th), 0, -cos(th)) facing sensor at origin
        n_plane = np.array([-np.sin(th), 0.0, -np.cos(th)])
        p0 = np.array([0.0, 0.0, 4.0])
        xs = np.linspace(-1.5, 1.5, 40)
        ys = np.linspace(-1.5, 1.5, 40)
        xx, yy = np.meshgrid(xs, ys)
        pts_plane = np.column_stack([xx.ravel(), yy.ravel(), p0[2] - (n_plane[0] * xx.ravel()) / n_plane[2]])
        origins = np.zeros_like(pts_plane)
        ranges = np.linalg.norm(pts_plane, axis=1)
        dirs = pts_plane / ranges[:, None]
        # Two passes (pass 1 builds initial gradient, pass 2 applies self-consistent grazing cosine!)
        field.integrate_rays(origins, dirs, ranges)
        field.integrate_rays(origins, dirs, ranges)
        # Held-out test rays
        test_xy = rng.uniform(-1.0, 1.0, size=(200, 2))
        pts_t = np.column_stack([test_xy[:, 0], test_xy[:, 1], p0[2] - (n_plane[0] * test_xy[:, 0]) / n_plane[2]])
        ref = np.linalg.norm(pts_t, axis=1)
        pred = field.cast_rays(np.zeros_like(pts_t), pts_t / ref[:, None], r_min=0.5, r_max=10.0)
        ok = np.isfinite(pred)
        out[f"plane_{deg}deg"] = dict(
            coverage_pct=float(100.0 * ok.mean()),
            median_cm=float(100.0 * np.median(np.abs(pred[ok] - ref[ok]))) if ok.any() else None,
        )

    # 2) Thin two-sided wall of thickness 0.50 m (h=0.20 m) observed from BOTH sides (+/- z)
    wall_field = SharedScalarField(h=0.15)
    for side in (-1.0, 1.0):
        z_face = side * 0.25
        o = np.tile([0.0, 0.0, side * 3.0], (900, 1))
        xs, ys = np.meshgrid(np.linspace(-1.2, 1.2, 30), np.linspace(-1.2, 1.2, 30))
        pts = np.column_stack([xs.ravel(), ys.ravel(), np.full(900, z_face)])
        v = pts - o
        r = np.linalg.norm(v, axis=1)
        wall_field.integrate_rays(o, v / r[:, None], r)
    wall_errs = []
    for side in (-1.0, 1.0):
        o = np.tile([0.0, 0.0, side * 3.0], (100, 1))
        xy = rng.uniform(-0.8, 0.8, size=(100, 2))
        pts = np.column_stack([xy[:, 0], xy[:, 1], np.full(100, side * 0.25)])
        v = pts - o
        ref = np.linalg.norm(v, axis=1)
        pred = wall_field.cast_rays(o, v / ref[:, None], r_min=0.5, r_max=6.0)
        ok = np.isfinite(pred)
        wall_errs.append(float(100.0 * np.median(np.abs(pred[ok] - ref[ok]))) if ok.any() else None)
    out["thin_wall_50cm_both_sides_cm"] = wall_errs
    return out


def _deskew_gt_rays(spin, t_gt, T_gt):
    """GT-posed world rays strictly for isolated geometry/false-loop probing."""
    Twl = interp_se3(t_gt, T_gt, spin["t"])
    orig = Twl[:, :3, 3]
    pts_w = np.einsum("nij,nj->ni", Twl[:, :3, :3], spin["pts"]) + orig
    vec = pts_w - orig
    rng = np.linalg.norm(vec, axis=1)
    return orig, vec / np.maximum(rng[:, None], 1e-12), rng


def probe1_oq01_surface(reader, t_gt, T_gt):
    """Held-out 64r rays (spin 1005) vs 5-spin growing SharedScalarField (1000..1004) at 64/16/8/4r."""
    test_spin = reader.read_spin(1005, rings=64)
    o_t, d_t, r_t = _deskew_gt_rays(test_spin, t_gt, T_gt)
    rng = np.random.default_rng(1701)
    sel = rng.choice(len(r_t), 1024, replace=False)
    o_t, d_t, r_t = o_t[sel], d_t[sel], r_t[sel]

    out = {}
    for n_spins in (1, 5):
        row = {}
        for rings in (64, 16, 8, 4):
            field = SharedScalarField(h=0.20)
            for s_idx in range(1000, 1000 + n_spins):
                sp = reader.read_spin(s_idx, rings=rings)
                o, d, r = _deskew_gt_rays(sp, t_gt, T_gt)
                field.integrate_rays(o, d, r, max_rays=12000, rng=rng)
            pred = field.cast_rays(o_t, d_t, r_min=0.7, r_max=30.0)
            st = ray_stats(pred, r_t, o_t[:, 2], d_t[:, 2])
            row[f"{rings}r"] = dict(
                vertices=field.num_vertices,
                coverage_pct=st["coverage_pct"],
                median_cm=st["median_cm"],
                p90_cm=st["p90_cm"],
                capped_cm=st["capped_cm"],
            )
        out[f"{n_spins}_spin_map"] = row
    return out


def probe2_false_loop_killer(reader, t_gt, T_gt):
    """Test Full-Ray Bayesian Mixture on real OQ01 revisit (spins 310..314 vs 2501) + 5 false places."""
    rng = np.random.default_rng(42)
    ref_field = SharedScalarField(h=0.20)
    for s_idx in range(310, 315):
        sp = reader.read_spin(s_idx, rings=64)
        o, d, r = _deskew_gt_rays(sp, t_gt, T_gt)
        ref_field.integrate_rays(o, d, r, max_rays=15000, rng=rng)

    # Center pose of reference submap (spin 312 end)
    T_ref_center = interp_se3(t_gt, T_gt, [reader.read_spin(312)["end"]])[0]

    def eval_query_at_pose(q_spin, T_q_world, n_rays=4096):
        # Use spin-end deskewed points placed at T_q_world
        T_q_gt = interp_se3(t_gt, T_gt, [q_spin["end"]])[0]
        o_gt, d_gt, r_gt = _deskew_gt_rays(q_spin, t_gt, T_gt)
        pts_w_gt = o_gt + d_gt * r_gt[:, None]
        # Express in spin-end local LiDAR frame
        R_inv = T_q_gt[:3, :3].T
        p_loc = (pts_w_gt - T_q_gt[:3, 3][None]) @ R_inv.T
        sel = rng.choice(len(p_loc), min(n_rays, len(p_loc)), replace=False)
        p_loc = p_loc[sel]
        # Place at candidate pose T_q_world
        pts_cand = p_loc @ T_q_world[:3, :3].T + T_q_world[:3, 3][None]
        orig_cand = np.broadcast_to(T_q_world[:3, 3], pts_cand.shape)
        vec = pts_cand - orig_cand
        r_cand = np.linalg.norm(vec, axis=1)
        d_cand = vec / np.maximum(r_cand[:, None], 1e-12)
        return full_ray_log_bayes_factor(ref_field, orig_cand, d_cand, r_cand)

    # True revisit: spin 2501 at its GT pose + small perturbations
    sp_true = reader.read_spin(2501, rings=64)
    T_true = interp_se3(t_gt, T_gt, [sp_true["end"]])[0]
    results = dict(ref_vertices=ref_field.num_vertices, true_revisit={}, false_places={})
    for shift_cm in (0, 5, 10, 20, 200):
        T_p = T_true.copy()
        T_p[0, 3] += shift_cm / 100.0
        results["true_revisit"][f"shift_{shift_cm}cm"] = eval_query_at_pose(sp_true, T_p)

    # 5 distinct false places placed right at the reference scanner center (just like Round-8's 54.08 m test!)
    for false_idx in (600, 900, 1200, 1500, 1800):
        sp_f = reader.read_spin(false_idx, rings=64)
        T_f_gt = interp_se3(t_gt, T_gt, [sp_f["end"]])[0]
        true_sep_m = float(np.linalg.norm(T_f_gt[:3, 3] - T_ref_center[:3, 3]))
        res = eval_query_at_pose(sp_f, T_ref_center)
        res["true_separation_m"] = true_sep_m
        results["false_places"][f"spin_{false_idx}"] = res

    # Verify strict 0-threshold separation (Delta_L > 0 for true <=10cm, Delta_L < 0 for ALL false places!)
    true_ok = all(results["true_revisit"][k]["total_log_bf"] > 0 for k in ("shift_0cm", "shift_5cm", "shift_10cm"))
    false_ok = all(v["total_log_bf"] < 0 for v in results["false_places"].values())
    results["zero_threshold_100pct_separation"] = bool(true_ok and false_ok)
    return results


def probe3_growing_map_tracking_single(reader, calib, imu, t_gt, T_gt, *, rings=64, start_idx=1000, n_spins=100):
    """Run BiasAwareForsterTracker on real OQ01 10 Hz spins (with deskewed spin 0, zero GT after t0)."""
    sp0 = reader.read_spin(start_idx, rings=rings)
    field = SharedScalarField(h=0.20)
    tracker = BiasAwareForsterTracker(field, calib["T_il"], imu, g_world=(0.0, 0.0, -9.81))
    # Initialize at spin 0 start so spin 0 itself is properly deskewed by 400 Hz IMU!
    T0_start = interp_se3(t_gt, T_gt, [sp0["start"]])[0]
    tracker.init_from_pose(T0_start, sp0["start"])

    t_start = time.perf_counter()
    est_poses, gt_poses = [], []
    for k in range(n_spins):
        sp = reader.read_spin(start_idx + k, rings=rings)
        T_est = tracker.step_spin(sp, max_reg_pts=1500, n_gn=4)
        est_poses.append(T_est)
        gt_poses.append(interp_se3(t_gt, T_gt, [sp["end"]])[0])
    elapsed = time.perf_counter() - t_start
    est = np.stack(est_poses, axis=0)
    gt = np.stack(gt_poses, axis=0)
    tm = trajectory_metrics(est, gt)
    return dict(
        n_spins=int(n_spins),
        elapsed_s=float(elapsed),
        ms_per_spin=float(1000.0 * elapsed / n_spins),
        vertices=field.num_vertices,
        final_bg_norm=float(np.linalg.norm(tracker.bg)),
        final_ba_norm=float(np.linalg.norm(tracker.ba)),
        **tm,
    )


def probe3_growing_map_tracking(reader, calib, imu, t_gt, T_gt, *, start_idx=1000, n_spins=100):
    """Run BiasAwareForsterTracker on real OQ01 10 Hz spins (zero GT input) across 64/16/8/4r."""
    return {
        f"{rings}r": probe3_growing_map_tracking_single(
            reader, calib, imu, t_gt, T_gt, rings=rings, start_idx=start_idx, n_spins=n_spins
        )
        for rings in (64, 16, 8, 4)
    }


def main():
    print("[stage0-implicit] Starting Stage 0 Track B CPU Falsification Probes...", flush=True)
    calib = load_oq01_calib()
    imu = load_oq01_imu()
    t_gt, T_gt = load_oq01_gt_lidar(T_bl=calib["T_bl"])
    reader = OQ01SpinReader()
    try:
        report = {}
        print("[1/4] Probe 0: Synthetic grazing planes & thin two-sided wall...", flush=True)
        report["probe0_synthetic"] = probe0_synthetic_geometry()
        print("  ", json.dumps(report["probe0_synthetic"]), flush=True)

        print("[2/4] Probe 1: Real OQ01 held-out 64r surface (1-spin vs 5-spin, 64/16/8/4r)...", flush=True)
        report["probe1_surface"] = probe1_oq01_surface(reader, t_gt, T_gt)
        print("  ", json.dumps(report["probe1_surface"]), flush=True)

        print("[3/4] Probe 2: Real OQ01 Exact First-Return Full-Ray Bayesian Mixture False-Loop Killer...", flush=True)
        report["probe2_false_loop"] = probe2_false_loop_killer(reader, t_gt, T_gt)
        print("  separation_ok=", report["probe2_false_loop"]["zero_threshold_100pct_separation"], flush=True)
        for k, v in report["probe2_false_loop"]["true_revisit"].items():
            print(
                f"    TRUE {k}: log_bf={v['total_log_bf']:+.1f} "
                f"(match={v['matched_within_2h']}, occ_viol={v['occlusion_contradictions']}, free_viol={v['freespace_contradictions']})",
                flush=True,
            )
        for k, v in report["probe2_false_loop"]["false_places"].items():
            print(
                f"    FALSE {k} (sep={v['true_separation_m']:.1f}m): log_bf={v['total_log_bf']:+.1f} "
                f"(match={v['matched_within_2h']}, occ_viol={v['occlusion_contradictions']}, free_viol={v['freespace_contradictions']})",
                flush=True,
            )

        print("[4/4] Probe 3: Real OQ01 10 Hz 100-spin (~10s) growing-map tracking (64/16/8/4r)...", flush=True)
        report["probe3_tracking_100spins"] = probe3_growing_map_tracking(reader, calib, imu, t_gt, T_gt, start_idx=1000, n_spins=100)
        for k, v in report["probe3_tracking_100spins"].items():
            print(f"    {k}: rigid_ate={v['rigid_ate_m']*100:.2f}cm, end={v['end_m']*100:.2f}cm, len={v['length_m']:.2f}m, {v['ms_per_spin']:.1f}ms/spin", flush=True)

        print("[5/5] Probe 4: Real OQ01 10 Hz 500-spin (~50s, ~70m) multi-turn endurance (64r & 16r)...", flush=True)
        report["probe4_tracking_500spins"] = {}
        for rings in (64, 16, 8):
            res_long = probe3_growing_map_tracking_single(reader, calib, imu, t_gt, T_gt, rings=rings, start_idx=500, n_spins=500)
            report["probe4_tracking_500spins"][f"{rings}r"] = res_long
            print(f"    500-spin {rings}r: rigid_ate={res_long['rigid_ate_m']*100:.2f}cm, end={res_long['end_m']*100:.2f}cm, len={res_long['length_m']:.2f}m, {res_long['ms_per_spin']:.1f}ms/spin", flush=True)

        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(json.dumps(report, indent=2))
        print(f"[stage0-implicit] Report saved to {OUT_PATH}", flush=True)
    finally:
        reader.close()


if __name__ == "__main__":
    main()
