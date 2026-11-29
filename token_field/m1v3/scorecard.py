"""Round-5 thresholds applied to paired measurements from one final checkpoint."""

import numpy as np


def paired_blocks(delta):
    delta = np.asarray(delta)
    assert delta.shape == (13,)
    rng = np.random.default_rng(1701)
    means = delta[rng.integers(13, size=(30000, 13))].mean(1)
    return dict(
        blocks=13,
        mean_cm=float(delta.mean()),
        ci95_cm=np.quantile(means, [0.025, 0.975]).tolist(),
    )


def turn_bootstrap(diff, turn):
    """Sample consecutive route intervals first, then select turns within each draw."""
    rng = np.random.default_rng(1701)
    width, n = 24, len(diff)
    samples = []
    for _ in range(30):
        starts = rng.integers(n - width + 1, size=(1000, (n + width - 1) // width))
        ids = (starts[..., None] + np.arange(width)).reshape(1000, -1)[:, :n]
        support = turn[ids]
        samples.extend((diff[ids] * support).sum(1) / support.sum(1))
    return dict(
        turns=int(turn.sum()),
        block_intervals=width,
        draws=30000,
        mean_benefit_deg=float(diff[turn].mean()),
        ci95_deg=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def scorecard(result):
    rows = []

    def check(name, value, *, lo=None, hi=None, strict=False):
        ok = np.isfinite(value)
        if lo is not None:
            ok &= value > lo if strict else value >= lo
        if hi is not None:
            ok &= value < hi if strict else value <= hi
        rows.append(
            dict(
                criterion=name,
                value=float(value) if np.isfinite(value) else None,
                threshold=dict(lo=lo, hi=hi, strict=strict),
                **{"pass": bool(ok)},
            )
        )

    for r in result["tum"]:
        for k in ("sim3_ate_m", "si_log_depth_rmse"):
            check(r["scene"] + " " + k + " ratio", r["ratios"][k], hi=1.05)
    traj = result["oq01"]["trajectory"]
    routes = {(r["rings"], r["condition"]): r for r in traj["routes"]}
    for key, limit in [
        ((8, "aligned"), 3.63),
        ((16, "aligned"), 3.65),
        ((8, "burst"), 3.91),
        ((8, "burst_no_imu"), 3.91),
    ]:
        row = routes[key]
        prefix = f"{key[0]}r/{key[1]} "
        check(prefix + "rigid ATE (m)", row["rigid_ate_m"], hi=limit)
        check(prefix + "fitted scale", row["sim3_scale"], lo=0.95, hi=1.05)
        if "burst" in key[1]:
            check(prefix + "outage intervals", row["outage"]["count"], lo=6, hi=6)
            check(
                prefix + "outage step-length ratio",
                row["outage"]["step_length_ratio"],
                lo=0.9,
                hi=1.1,
            )
            check(
                prefix + "outage translation MAE (m)", row["outage"]["t_mae_m"], hi=0.40
            )
    match = routes[8, "matched"]
    check("matched RPE10 (degrees)", match["rpe10"]["deg"], hi=1.60)
    check("matched RPE10 (m)", match["rpe10"]["m"], hi=0.57)
    check("matched RPE50 (degrees)", match["rpe50"]["deg"], hi=3.75)
    check("matched turns", match["turn"]["count"], lo=152, hi=152)
    check("matched turn error (degrees)", match["turn"]["r_mae_deg"], hi=0.50)
    for label in ("delayed", "imu_zero"):
        check(
            "matched mean turn error vs " + label,
            match["turn"]["r_mae_deg"],
            hi=0.9 * routes[8, label]["turn"]["r_mae_deg"],
        )
        check(
            "paired benefit vs " + label + " lower CI (degrees)",
            traj["paired_turns"][label]["ci95_deg"][0],
            lo=0.0,
            strict=True,
        )
    windows = result["oq01"]["windows"]
    for ring in ("16", "64_wh"):
        geom = windows["pooled_frustum"][ring + "/aligned/native"]
        check(ring + " native evaluation firings", geom["n"], lo=1104, hi=1104)
        check(ring + " native capped error (cm)", geom["capped_cm"], hi=30.0)
        check(ring + " native coverage (%)", geom["coverage_pct"], lo=97.0)
    for label, paired in windows["paired_8r"].items():
        check(
            "8r aligned minus " + label + " mean (cm)",
            paired["mean_cm"],
            hi=0.0,
            strict=True,
        )
        check(
            "8r aligned minus " + label + " upper CI (cm)",
            paired["ci95_cm"][1],
            hi=0.0,
            strict=True,
        )
    panel = result["panel"]
    check("legacy panel loss", panel["scene_balanced_mean_loss"], hi=0.403)
    clips = panel["clips"]
    for key, upper in (("observed_mae_m", 0.483), ("unobserved_mae_m", 2.280)):
        values = [r["aligned"][key] for r in clips if r["aligned"][key] is not None]
        check("panel " + key, np.mean(values) if values else np.nan, hi=upper)
    for family, lower, upper in (("fixed", 0.95, 1.05), ("regenerated", 0.85, 1.15)):
        for gamma in (0.5, 2.0):
            probes = [p for row in clips for p in row[family] if p["scale"] == gamma]
            for key in ("depth_slope", "translation_slope"):
                values = [p[key] for p in probes if p[key] is not None]
                check(
                    f"{family} x{gamma} {key}",
                    np.mean(values) if values else np.nan,
                    lo=lower,
                    hi=upper,
                )
    return dict(
        decision="Go" if all(r["pass"] for r in rows) else "No-Go", criteria=rows
    )


def print_scorecard(card):
    print("Go/No-Go Scorecard")
    print(f"{'Result':6}  {'Criterion':64} {'Measured':>10}  Threshold")
    for row in card["criteria"]:
        limit = row["threshold"]
        lo, hi = limit["lo"], limit["hi"]
        if lo == hi:
            target = f"= {lo:g}"
        elif lo is None:
            target = ("< " if limit["strict"] else "≤ ") + f"{hi:g}"
        elif hi is None:
            target = ("> " if limit["strict"] else "≥ ") + f"{lo:g}"
        else:
            target = f"[{lo:g}, {hi:g}]"
        status = "PASS" if row["pass"] else "FAIL"
        value = "missing" if row["value"] is None else f"{row['value']:.6g}"
        print(f"{status:6}  {row['criterion']:64} {value:>10}  {target}")
    print(card["decision"], flush=True)
