"""Route geometry and paired localization errors in the same start-pose gauge."""

import json
import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from poses import matrices, interpolate

root = Path(sys.argv[1])
s = json.loads((root / "scores.json").read_text())
pin = np.load(root / "pin-fast/trajectory.npz")
raw = np.loadtxt(root / "raw/gt-tum.txt")
raw = raw[np.argsort(raw[:, 0])]
_, i = np.unique(raw[:, 0], return_index=True)
raw = raw[i]
bl = np.diag([-1.0, -1.0, 1.0, 1.0])
bl[2, 3] = 0.124
ts = pin["time"]
near = np.searchsorted(raw[:, 0], ts).clip(1, len(raw) - 1)
take = (ts >= raw[0, 0]) & (ts <= raw[-1, 0]) & (raw[near, 0] - raw[near - 1, 0] < 0.25)
ts = ts[take]
gt = interpolate(raw[:, 0], matrices(raw) @ bl, ts)
g0 = np.linalg.inv(gt[0]) @ gt
g0 = g0[:, :3, 3]
fig, axes = plt.subplots(
    2,
    1,
    figsize=(8.4, 6.7),
    gridspec_kw={"height_ratios": [1.2, 1]},
    layout="constrained",
)
ax, low = axes
ax.plot(g0[:, 0], g0[:, 1], color="#263e53", lw=2, label="TLS reference")
fast = pin["lio"][take]
ll = np.linalg.inv(fast[0]) @ fast
ax.plot(ll[:, 0, 3], ll[:, 1, 3], color="#dd8125", lw=0.8, label="FAST-LIO2")
ev = json.loads((root / "visual.json").read_text())
ix = np.array([e["nodes"][5] for e in ev if e["accepted"]], dtype=int)
ax.scatter(
    ll[:, 0, 3][np.searchsorted(ts, pin["time"][ix]).clip(0, len(ts) - 1)],
    ll[:, 1, 3][np.searchsorted(ts, pin["time"][ix]).clip(0, len(ts) - 1)],
    marker="o",
    s=24,
    facecolors="none",
    edgecolors="#19857d",
    label="Accepted visual revisit",
)
ax.set(
    aspect="equal",
    xlabel="x (m)",
    ylabel="y (m)",
    title="Oxford Spires · Observatory Quarter 01",
)
ax.legend(loc="best", fontsize=8)
for key, path, color in [
    ("Full support", root, "#126f82"),
    ("1/8 support", root / "sparse", "#ae5d24"),
]:
    g = np.load(path / "graphs.npz")
    curves = {}
    for arm in ("shared", "token"):
        x = g[arm][take]
        xp = np.linalg.inv(x[0]) @ x
        curves[arm] = np.linalg.norm(xp[:, :3, 3] - g0, axis=1)
    low.plot(
        ts - ts[0],
        100 * (curves["token"] - curves["shared"]),
        color=color,
        lw=1.4,
        label=key,
    )
low.axhline(0, color="#273849", lw=0.7)
low.set(
    xlabel="Elapsed time (s)",
    ylabel="Token minus shared error (cm)",
    title="Final graph · difference in position error, aligned at start",
)
low.legend(fontsize=8)
for a in axes:
    a.spines[["right", "top"]].set_visible(False)
    a.grid(alpha=0.15)
fig.savefig(root / "route.png", dpi=180)
