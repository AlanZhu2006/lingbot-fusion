"""Open TLS reference only after all proposals and graph trajectories have been produced."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "long_sequence"), str(ROOT)]
from poses import matrices, interpolate  # noqa: E402
from trajectory_metrics import trajectory_metrics  # noqa: E402
from prepare import front_samples, unproject, world  # noqa: E402

ROUTE = ROOT / "runs/long-oxford"
ARMS = ("frozen", "shared8", "token", "head")


def relative_error(g, t):
    d = np.linalg.inv(g) @ t
    return dict(
        m=float(np.linalg.norm(d[:3, 3])),
        deg=float(np.rad2deg(Rotation.from_matrix(d[:3, :3]).magnitude())),
    )


class Reference:
    def __init__(self):
        raw = np.loadtxt(ROUTE / "raw/gt-tum.txt")
        raw = raw[np.argsort(raw[:, 0], kind="stable")]
        _, idx = np.unique(raw[:, 0], return_index=True)
        raw = raw[idx]
        bl = np.diag([-1.0, -1.0, 1.0, 1.0])
        bl[2, 3] = 0.124
        self.time = raw[:, 0]
        self.wl = matrices(raw) @ bl
        cal = yaml.safe_load((ROUTE / "raw/cam-lidar-imu.yaml").read_text())
        self.cl = np.stack([cal[f"cam{k}"]["T_cam_lidar"] for k in range(3)])

    def valid(self, t):
        ix = np.searchsorted(self.time, t).clip(1, len(self.time) - 1)
        return (
            (t >= self.time[0])
            & (t <= self.time[-1])
            & ((self.time[ix] - self.time[ix - 1]) < 0.25)
        )

    def args(self, t):
        mask = self.valid(t)
        truth = interpolate(self.time, self.wl, t[mask])
        d = np.r_[0, np.linalg.norm(np.diff(truth[:, :3, 3], axis=0), axis=1).cumsum()]
        return mask, truth, d


def live_metrics(ref, dirs, assessed, common=False):
    seqs = {k: np.load(v / "trajectory.npz") for k, v in dirs.items()}
    b = seqs["repeat"]
    args = ref.args(b["time"])
    feedback = {}
    for k, sp in seqs.items():
        assert np.array_equal(b["time"], sp["time"])
        logs = json.loads((dirs[k] / "deliveries.json").read_text())
        feedback[k] = logs
        if k != "repeat":
            assert {r["event"] for r in logs} == {
                r["name"] for r in assessed if r["accepted"]
            }
    first = min(
        [r["arrival"] for arm in feedback.values() for r in arm],
        default=len(b["time"]),
    )
    result = {
        k: dict(
            final=trajectory_metrics(sp["pgo"], *args),
            causal=trajectory_metrics(sp["causal"], *args),
            prefix_max_translation_m=float(
                np.linalg.norm(
                    b["causal"][:first, :3, 3] - sp["causal"][:first, :3, 3], axis=1
                ).max()
            ),
            prefix_max_rotation_deg=float(
                np.rad2deg(
                    Rotation.from_matrix(
                        b["causal"][:first, :3, :3].transpose(0, 2, 1)
                        @ sp["causal"][:first, :3, :3]
                    ).magnitude()
                ).max()
            ),
            first_external_node=first,
            nodes=len(sp["time"]),
            native_loops=len(sp["loops"]),
            feedback=feedback[k],
        )
        for k, sp in seqs.items()
    }
    if common:
        for sample in seqs.values():
            assert np.array_equal(sample["causal"][:first], b["causal"][:first]), (
                "Nonidentical causal prefix"
            )
        clone = seqs["frozen_repeat"]
        original = seqs["frozen"]
        result["frozen_repeat"]["identical_final_poses"] = bool(
            np.array_equal(clone["pgo"], original["pgo"])
        )
        result["frozen_repeat"]["max_null_translation_m"] = float(
            np.linalg.norm(
                clone["pgo"][:, :3, 3] - original["pgo"][:, :3, 3], axis=1
            ).max()
        )
    return result


def main(out, dest, live, common):
    ref = Reference()
    graph = out / "pin-input"
    fast = np.loadtxt(ROUTE / "rate10/fast/poses.txt")
    wl = matrices(fast)
    dense = np.load(ROUTE / "rate10/pin-fast/trajectory.npz")
    scans = sorted((ROUTE / "rate10/fast/deskew").glob("*.bin"))
    meta = json.loads((out / "visits.json").read_text())
    assessed = []
    for e in meta["events"]:
        d = out / "events" / e["name"]
        edge = json.loads((d / "edge.json").read_text())
        t = np.array(e["times"])[[0, 6]]
        cams = np.asarray(e["cameras"])[[0, 6]]
        assert ref.valid(t).all()
        wc = interpolate(ref.time, ref.wl, t) @ np.linalg.inv(ref.cl[cams])
        true = np.linalg.inv(wc[0]) @ wc[1]
        row = {
            k: edge[k]
            for k in (
                "name",
                "accepted",
                "bc_s",
                "ab_s",
                "cameras",
                "ab_matches",
                "ac_matches",
                "departure_m",
            )
        }
        row.update(
            inliers=edge.get("inliers", 0),
            coverage=edge.get("coverage", 0),
            factor={k: relative_error(true, T) for k, T in edge["factors"].items()},
        )
        # Withheld physical scan strictly after C; observations for fitting stop at B.
        scan = np.searchsorted(fast[:, 0], t[1], side="right")
        assert 0 < fast[scan, 0] - t[1] < 0.15
        xyz = np.fromfile(scans[scan], "<f4").reshape(-1, 4)[:, :3]
        rng = np.linalg.norm(xyz, axis=1)
        cam_scan = (
            ref.cl[cams[-1]]
            @ np.linalg.inv(interpolate(fast[:, 0], wl, [t[1]])[0])
            @ wl[scan]
        )
        zmap = np.load(d / "c-depth.npz")
        pix, z = front_samples(
            world(xyz[(rng > 1) & (rng < 35)], cam_scan),
            np.load(d / "input.npz")["K"],
            zmap["frozen"].shape,
        )
        use = (z > 0.7) & (z < 25)
        pix = pix[use]
        z = z[use]
        row.update(
            c_rays=len(z),
            depth_mae={
                k: float(np.mean(np.abs(zmap[k][pix[:, 1], pix[:, 0]] - z)))
                for k in ARMS
            },
            steps={k: v["chosen"] for k, v in edge["notes"].items()},
        )
        if edge.get("consensus_ids"):
            observation = np.load(d / "input.npz")
            ids = np.asarray(edge["consensus_ids"])
            uv = observation["uv"][ids]
            pix = np.rint(uv).astype(int)
            xy = observation["xy"][ids]
            K = observation["K"]
            expected = np.linalg.inv(observation["poses"][0]) @ observation["poses"][6]
            ray_c = unproject(uv, np.ones(len(uv)), K) @ expected[:3, :3].T
            ray_a = unproject(xy, np.ones(len(uv)), K)
            cos = (ray_c * ray_a).sum(1) / (
                np.linalg.norm(ray_c, axis=1) * np.linalg.norm(ray_a, axis=1)
            )
            row["median_parallax_deg"] = float(
                np.median(np.rad2deg(np.arccos(np.clip(cos, -1, 1))))
            )
            frozen_T = np.asarray(edge["factors"]["frozen"])
            projected = {}
            for arm in ARMS:
                zz = zmap[arm][pix[:, 1], pix[:, 0]]
                pt = world(unproject(uv, zz, K), frozen_T) @ K.T
                projected[arm] = pt[:, :2] / pt[:, 2:]
            row["median_match_pixel_change"] = {
                k: float(np.median(np.linalg.norm(v - projected["frozen"], axis=1)))
                for k, v in projected.items()
            }
        assessed.append(row)
    args = ref.args(dense["time"])
    graphs = {}
    for path in sorted(out.glob("*.npz")):
        if not (
            path.name.startswith("pin-sigma-")
            or path.name in ("lio.npz", "association-pin.npz")
        ):
            continue
        with np.load(path) as traj:
            graphs[path.stem] = {
                k: trajectory_metrics(v, *args) for k, v in traj.items()
            }
    assert {"pin-sigma-1", "pin-sigma-0.5", "pin-sigma-2", "lio"} <= graphs.keys()
    res = dict(
        graph_frames=len(dense["time"]),
        scored=int(args[0].sum()),
        length_m=float(args[2][-1]),
        pin_loops=len(dense["loops"]),
        events=assessed,
        graphs=graphs,
    )
    if (out / "assoc-input/association.json").exists():
        res["association"] = json.loads(
            (out / "assoc-input/association.json").read_text()
        )
        for row in res["association"]:
            e = next(x for x in meta["events"] if x["name"] == row["name"])
            t = np.asarray(e["times"])[[0, 6]]
            cams = np.asarray(e["cameras"])[[0, 6]]
            wc = interpolate(ref.time, ref.wl, t) @ np.linalg.inv(ref.cl[cams])
            for arm in row["arms"].values():
                if arm.get("factor") is not None:
                    arm["error"] = relative_error(
                        np.linalg.inv(wc[0]) @ wc[1], arm["factor"]
                    )
    if live:
        dirs = dict(
            repeat=ROOT / "runs/late-loop/pin-input/closed-full-repeat",
            token=graph / "closed-full-token",
            head=graph / "closed-full-head",
            frozen=graph / "closed-full-frozen",
            shared8=graph / "closed-full-shared8",
            frozen_repeat=out / "repeatability/closed-full-frozen",
        )
        res["live"] = live_metrics(ref, dirs, assessed)
        if common:
            directory = graph / "common-state"
            res["common_live"] = live_metrics(
                ref, {k: directory / k for k in dirs}, assessed, common=True
            )
            res["boundary"] = json.loads((directory / "boundary.json").read_text())
    dest.parent.mkdir(exist_ok=True, parents=True)
    dest.write_text(json.dumps(res, indent=2, allow_nan=False))
    print(
        len(assessed),
        [r["name"] for r in assessed if r["accepted"]],
        {
            k: round(v["ate_m"], 5)
            for k, v in graphs["pin-sigma-1"].items()
            if not k.endswith("_online")
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--live", action="store_true")
    p.add_argument("--common", action="store_true")
    a = p.parse_args()
    main(a.out, a.dest, a.live, a.common)
