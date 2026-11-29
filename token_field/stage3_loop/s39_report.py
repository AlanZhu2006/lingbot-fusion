"""Human-readable S3-9 dev tables; no scoring or method choices."""
from s39_run import RINGS, OUT

ARMS=("D2","A0","A1","A2","A3")
SESSIONS=("oq02","oq01")


def quarters(m):
    return " / ".join(f"{q:.3f}" for q in m["quarter_rmse_m"])


def ratio(m):
    return " / ".join(f"{m[u]['max_over_mean']:.2f}" for u in ("m","deg"))


def report(data,v):
    lines=["# S3-9 dev · retired odometry in the joint pose graph","",
           (OUT/"dev_preregistration.md").read_text().strip(),"",
           f"**Dev {'PASS' if v['passes'] else 'FAIL'}.** OQ02 map ATE met D2 in {len(v['ate_cases'])}/4 settings. "
           f"Translational RPE10 met the limit in {len(v['rpe_cases'])}/4, with {v['false_edges_oq02']} false edges.","",
           "All measurements, counts and times below are dev. OQ01 is the standalone graph. OQ02 uses its within-session and OQ01-to-OQ02 loops. Prior-session odometry is available in full when OQ02 begins. A0–A2 and the lagged D2 comparator are the verified S3-8 results.","",
           "## Map ATE / translational RPE10, metres","",
           "| Route | Rings | D2 lagged | A0 | A1 | A2 | A3 | A3 RPE10 change vs D2 |","|---|---:|---|---|---|---|---|---:|"]
    for s in SESSIONS:
        for r in RINGS:
            arms=data[s][str(r)]["arms"]
            cells=[f"{arms[a]['rigid_ate_m']:.4f} / {arms[a]['rpe10']['m']:.4f}" for a in ARMS]
            lines.append(f"| {s} | {r} | "+" | ".join(cells)+f" | {arms['A3']['delta_rpe10_m_pct']:+.2f}% |")
    lines.extend(["","## Corrected maps and edge deformation","",
        "Each trajectory uses one whole-route rigid alignment. Quarter boundaries follow reference travel distance. RPE10 includes every valid 10 m pair. T/F denotes accepted true/false edges; W/X denotes within/cross-session edges. Edge deformation is the maximum divided by the mean adjacent-edge discrepancy, shown for translation and rotation. Both live-reference and lagged-reference ratios are reported so arms can be compared on the same reference. D2 on its own edges has zero deformation, so the ratio is undefined.","",
        "| Route | Rings | Arm | T/F | W/X | ATE m | RPE10 m / ° | Δ RPE10 m vs D2 | Quarter RMSE m | Max/mean vs live tr / rot | Max/mean vs lag tr / rot |",
        "|---|---:|---|---|---|---:|---|---:|---|---|---|"])
    for s in SESSIONS:
        for r in RINGS:
            for a in ARMS:
                m=data[s][str(r)]["arms"][a]; c=m["accepted"]
                lag="—" if a=="D2" else ratio(m["deformation_vs_lag"])
                lines.append(f"| {s} | {r} | {a} | {c['true']}/{c['false']} | {c['within']}/{c['cross']} | {m['rigid_ate_m']:.4f} | {m['rpe10']['m']:.4f} / {m['rpe10']['deg']:.3f} | {m['delta_rpe10_m_pct']:+.2f}% | {quarters(m)} | {ratio(m['deformation_vs_live'])} | {lag} |")
    lines.extend(["","## Live D2 odometry shared by all arms","",
        "| Route | Rings | ATE m | RPE10 m / ° | Pairs | Quarter RMSE m |","|---|---:|---:|---|---:|---|"])
    for s in SESSIONS:
        for r in RINGS:
            m=data[s][str(r)]["live"]
            lines.append(f"| {s} | {r} | {m['rigid_ate_m']:.4f} | {m['rpe10']['m']:.4f} / {m['rpe10']['deg']:.3f} | {m['rpe10']['n']} | {quarters(m)} |")
    lines.extend(["","## Extra loop insertion latency","",
        "Measured from the live query publication to the same query’s D2 retirement in sensor time. Each accepted loop has one row in dev_loop_latency.csv. The online map-from-odometry transform becomes available at the first retirement and uses the optimized query and the live pose of that same query. A global map transform is undefined on earlier live releases.","",
        "| Route | Rings | Accepted | Extra frames min / median / max | Extra seconds min / median / max | Live frames before map gauge |",
        "|---|---:|---:|---|---|---:|"])
    for s in SESSIONS:
        for r in RINGS:
            m=data[s][str(r)]["arms"]["A3"]; c=m["accepted"];lat=m["latency"]
            f=" / ".join(f"{lat['extra_frames'][k]:g}" for k in ("min","median","max"))
            t=" / ".join(f"{lat['extra_seconds'][k]:.6f}" for k in ("min","median","max"))
            lines.append(f"| {s} | {r} | {c['true']+c['false']} | {f} | {t} | {m['pre_gauge_live_frames']} |")
    lines.extend(["","The replay checked every D2 solve record and reproduced stored live poses, retired poses and retirement clocks exactly. Edge covariances use the locally Gaussian fixed-lag linearization at edge release, with the older camera’s retained QR conditional and endpoint cross-covariance. The A3 final objective for each graph was independently reconstructed from its retired odometry factors and frozen loop factors.",""])
    with (OUT/"dev_report.md").open("x") as f:f.write("\n".join(lines))
