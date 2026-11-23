"""Paired pose factors on a fixed 2D and explicit-depth consensus. No reference data used."""

import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
import cv2
import torch
from scipy.spatial.transform import Rotation

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base))
from prepare import build, unproject  # noqa: E402
from train import Reader, adapt as fit_shared, rows, prediction  # noqa: E402
from native_ttt import Event, commit, load_head  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("root", type=Path)
p.add_argument("--variant", default="full")
args = p.parse_args()
root = args.root
variant = args.variant
src = root if variant == "full" else root / variant
head = load_head(base / "weights/lingbot-map.pt")
shared = Reader().eval()
shared.load_state_dict(
    torch.load(base / "runs/pilot/fit-shared/reader.pt", weights_only=True)
)
local = Reader().eval()
local.load_state_dict(
    torch.load(base / "runs/pilot/fit-lidar/reader.pt", weights_only=True)
)
prior = base / "runs/pilot/fit-native-lidar"
basis = torch.load(prior / "directions.pt", weights_only=True).cuda()
spec = json.loads((prior / "results.json").read_text())
torch.set_num_threads(2)
cv2.setNumThreads(1)
output = []
for folder in sorted((src / "events").iterdir()):
    name = folder.name
    loop = np.load(root / "events" / name / "loop.npz")
    prep = src / "prepared" / name
    prep.mkdir(parents=True, exist_ok=True)
    build(
        folder,
        root / "features" / (name + ".npz"),
        root / "pin-fast" / "anchors" / (name + ".npz"),
        None,
        None,
        prep,
        12,
        loop["uv"],
    )
    e = Event(root, prep)
    row = rows(e.data, "loop")
    with torch.no_grad():
        tic = time.perf_counter()
        theta, accepted = fit_shared(shared, e.data, "shared")
        sm = (time.perf_counter() - tic) * 1000
        explicit = prediction(shared, row, None, "explicit")
        zs = prediction(shared, row, theta, "shared")
        tic = time.perf_counter()
        local_theta, _ = fit_shared(local, e.data, "lidar")
        local_ms = (time.perf_counter() - tic) * 1000
        zl = prediction(local, row, local_theta, "lidar")
    torch.cuda.synchronize()
    start = time.perf_counter()
    code, ok, initial, final, zeros, updated = commit(
        head, e, basis, spec["selected_rate"], spec["steps"], "lidar"
    )
    torch.cuda.synchronize()
    tm = (time.perf_counter() - start) * 1000

    def predicted(index, r, old, new):
        uv = r["uv"].round().long()
        dz = (
            (new.log() - old.log()).clamp(-0.5, 0.5).cpu()[uv[:, 1], uv[:, 0]]
            if ok
            else 0
        )
        return (
            (r["base"].log() + dz) * (1 - r["blend"]) + r["explicit"].log() * r["blend"]
        ).exp()

    err_s = []
    err_t = []
    signed = []
    cells = []
    with torch.no_grad():
        z0 = e.decode(head, 5)
        z1 = e.decode(head, 5, e.route(5, code, basis)) if ok else z0
        zt = predicted(5, row, z0, z1)
        for i in (3, 4):
            ck = rows(e.data, "check" + str(i))
            mask = (ck["z"] > 0.7) & (ck["z"] < 14) & (ck["cell"] < e.num_cells)
            s = (
                (prediction(shared, ck, theta, "shared")[mask] / ck["z"][mask])
                .log()
                .numpy()
            )
            n = (
                (predicted(i, ck, zeros[i], updated[i])[mask] / ck["z"][mask])
                .log()
                .numpy()
            )
            signed.extend(s)
            cells.extend(ck["cell"][mask].tolist())
            err_s.extend(abs(s))
            err_t.extend(abs(n))
    cells = np.array(cells)
    signed = np.array(signed)
    median_by_cell = [
        np.median(signed[cells == k])
        for k in np.unique(cells)
        if (cells == k).sum() >= 4
    ]
    hetero = (
        float(np.subtract(*np.percentile(median_by_cell, [75, 25])))
        if len(median_by_cell) >= 4
        else 0.0
    )
    se = float(np.mean(err_s)) if err_s else 0.0
    te = float(np.mean(err_t)) if err_t else 0.0
    uv, xy = loop["uv"], loop["xy"]
    K = e.data["K"].numpy()
    depths = {
        "explicit": explicit.numpy(),
        "shared": zs.numpy(),
        "token": zt.numpy(),
        "cell8": zl.numpy(),
    }
    points = unproject(uv, depths["explicit"], K)
    cv2.setRNGSeed(402)
    success, rv, tv, ind = cv2.solvePnPRansac(
        points,
        xy,
        K,
        None,
        iterationsCount=300,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    meta = json.loads((folder / "event.json").read_text())
    info = dict(
        name=name,
        **meta,
        shared_ms=sm,
        cell8_ms=local_ms,
        token_ms=tm,
        shared_commit=accepted,
        token_commit=ok,
        shared_support=se,
        token_support=te,
        heterogeneity=hetero,
        check_count=len(err_s),
        cells_with_four=len(median_by_cell),
        addressed=float((row["cell"] < e.num_cells).float().mean()),
        surface_blend=float(row["blend"].mean()),
        native_support_gain=(initial - final) / max(initial, 1e-10),
        factors={},
    )
    if success and len(ind) >= 10:
        ids = ind.ravel()
        np.savez_compressed(
            prep / "factor_rays.npz",
            uv=uv[ids],
            **{k: z[ids] for k, z in depths.items()},
        )
        coverage = float(
            cv2.contourArea(cv2.convexHull(uv[ids].astype("f4"))) / (336 * 252)
        )
        info.update(inliers=len(ids), coverage=coverage)
        estimated = np.load(folder / "observations.npz")["poses"]
        expected = np.linalg.inv(estimated[0]) @ estimated[5]
        ray_c = unproject(uv[ids], np.ones(len(ids)), K) @ expected[:3, :3].T
        ray_a = unproject(xy[ids], np.ones(len(ids)), K)
        cosine = (ray_c * ray_a).sum(1) / (
            np.linalg.norm(ray_c, axis=1) * np.linalg.norm(ray_a, axis=1)
        )
        info["median_parallax_deg"] = float(
            np.median(np.rad2deg(np.arccos(cosine.clip(-1.0, 1.0))))
        )
        info["median_match_depth_m"] = float(np.median(depths["shared"][ids]))
        info["mean_depth_change_m"] = float(
            np.mean(abs(depths["shared"][ids] - depths["token"][ids]))
        )
        for method, z in depths.items():
            xyz = unproject(uv[ids], z[ids], K)
            r, v = cv2.solvePnPRefineLM(xyz, xy[ids], K, None, rv.copy(), tv.copy())
            m = np.eye(4)
            m[:3, :3] = cv2.Rodrigues(r)[0]
            m[:3, 3] = v[:, 0]
            info["factors"][method] = m.tolist()
        innovation = np.linalg.inv(expected) @ np.array(info["factors"]["explicit"])
        info["accepted"] = bool(
            coverage >= 0.035
            and np.linalg.norm(innovation[:3, 3]) < 2.0
            and Rotation.from_matrix(innovation[:3, :3]).magnitude() < np.deg2rad(15)
        )
    else:
        info.update(inliers=0, coverage=0.0, accepted=False)
    info["attempt_gate"] = (
        len(err_s) >= 60 and len(median_by_cell) >= 8 and hetero >= 0.035
    )
    info["select_token"] = bool(
        info["attempt_gate"] and ok and se - te > 0.003 and te < 0.90 * se
    )
    output.append(info)
    print(
        name, info["inliers"], info["accepted"], round(se, 4), round(te, 4), flush=True
    )
(src / "visual.json").write_text(json.dumps(output, indent=2, allow_nan=False))
