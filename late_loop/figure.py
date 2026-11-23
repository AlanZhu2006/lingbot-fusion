"""Draw the physical visit times and within-backend ATE differences in millimetres."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
dest = root / "reports/late-loop"
r = json.loads((dest / "results.json").read_text())
q = json.loads((root / "runs/late-loop/token-retrieval/visits.json").read_text())
fig = plt.figure(figsize=(12, 5.5), layout="constrained")
axes = fig.subplot_mosaic([["visits", "graph", "live"]], width_ratios=[1.5, 1, 1])
v = axes["visits"]
colors = ["#306bb5", "#e48a28", "#25826f"]
labels = ["A · store", "B · write", "C · query"]
start = np.loadtxt(root / "runs/long-oxford/fast/poses.txt", max_rows=1)[0]
for i, e in enumerate(q["events"], start=1):
    times = np.array(e["times"])[[0, 4, 6]] - start
    v.plot(times, [i] * 3, color="#a6b2bf", lw=1)
    for t, c, tag in zip(times, colors, labels):
        v.scatter(t, i, color=c, s=47, zorder=3, label=tag if i == 1 else None)
v.set_yticks(range(1, len(q["events"]) + 1))
v.invert_yaxis()
v.set(
    xlabel="Time on route (s)",
    ylabel="Revisit opportunity",
    title="Three separate visits",
)
v.legend(
    loc="lower center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=8, frameon=False
)
arms = ["shared8", "token", "head"]
labs = ["Shared 8D", "Token TTT", "DPT TTT"]
for ax, curve, title in [
    (axes["graph"], r["graphs"]["pin-sigma-1"], "Fixed PIN graph · 10 Hz"),
    (
        axes["live"],
        {k: v["final"] for k, v in r.get("common_live", r["live"]).items()},
        "Matched PIN replay · 2 Hz",
    ),
]:
    values = [1000 * (curve[k]["ate_m"] - curve["frozen"]["ate_m"]) for k in arms]
    ax.axvline(0, color="#57616b", linewidth=0.8)
    for i, (val, c) in enumerate(zip(values, ["#647c8b", "#25826f", "#bf653e"])):
        ax.plot([0, val], [i, i], lw=2, color=c)
        ax.scatter(val, i, s=50, color=c)
    ax.set_yticks(range(3), labels=labs)
    ax.set_ylim(2.55, -0.55)
    ax.set(
        xlabel="Final ATE difference (mm)\nrelative to frozen visual factors",
        title=title,
    )
    ax.margins(x=0.2)
for ax in axes.values():
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", lw=0.5, alpha=0.3)
fig.savefig(dest / "later-revisits.png", dpi=160)
