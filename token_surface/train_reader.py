"""Fit a small relative-pose-conditioned surface reader using only scene-disjoint indoor simulations."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from conditional import View, Reader, candidates, front_samples, unproject, world

ROOT = Path(__file__).resolve().parents[1]


def samples(folder):
    original = ROOT / "runs/pilot/events" / folder.name
    pred = np.load(ROOT / "runs/pilot/features" / f"{folder.name}.npz")
    obs = np.load(folder / "observations.npz")
    truth = np.load(original / "reference.npz")["depth"].astype("f4")
    true_pose = np.load(original / "observations.npz")["poses"]
    est = obs["poses"]
    K = obs["K"]
    meta = json.loads((folder / "event.json").read_text())
    ratios = []
    z = pred["depth"]
    h, w = z.shape[1:]
    for a in (0, 1):
        uv, d = front_samples(obs[f"scan_{a}"], K, (h, w))
        ok = (d > 0.7) & (d < 25)
        x, y = uv[ok].T
        ratios.extend(d[ok] / z[a, y, x])
    z = z * np.median(ratios)
    ft = pred["features"].astype("f4")
    rgb = obs["rgb"]
    view = {a: View(z[a], rgb[a], ft[a], obs[f"scan_{a}"]) for a in (0, 1, 3, 4)}
    out = []
    rng = np.random.default_rng(int(meta["seed"]))
    for j, near, nxt in ((3, [0, 1], 4), (4, [1, 3], 5)):
        xx, zz, ok = candidates(
            view[j], [(view[a], np.linalg.inv(est[j]) @ est[a]) for a in near], K
        )
        yt, xt = np.indices((h, w))
        pix = np.c_[xt.ravel(), yt.ravel()]
        lab = truth[j].ravel()
        T = np.linalg.inv(true_pose[nxt]) @ true_pose[j]
        p = world(unproject(pix, lab, K), T)
        r = p @ K.T
        u = r[:, :2] / np.maximum(r[:, 2:], 0.2)
        ix, iy = np.rint(u).astype(int).T
        visible = (
            (ix >= 0)
            & (ix < w)
            & (iy >= 0)
            & (iy < h)
            & (p[:, 2] > 0.6)
            & (lab > 0.7)
            & (lab < 25)
            & ok[:, 1:].any(1)
        )
        idx = np.flatnonzero(visible)
        idx = idx[
            abs(truth[nxt, iy[idx], ix[idx]] - p[idx, 2]) < 0.06 + 0.02 * p[idx, 2]
        ]
        if len(idx) < 64:
            continue
        idx = rng.choice(idx, size=min(len(idx), 1500), replace=False)
        ray = unproject(pix[idx], np.ones(len(idx)), K)
        bearing = p[idx, :2] / p[idx, 2:]
        pack = [xx[idx], zz[idx], ok[idx], lab[idx], ray, T, bearing]
        out.append(
            (
                meta["scene"],
                [
                    torch.as_tensor(
                        a, dtype=torch.bool if a.dtype == bool else torch.float32
                    )
                    for a in pack
                ],
            )
        )
    return out


def objective(model, pack, mode="trained"):
    x, values, mask, target, ray, T, uv = pack
    if mode == "base":
        z = values[:, 0]
    elif mode == "uniform":
        z = 1 / (
            (mask.float() / mask.sum(1, keepdim=True)) / values.clamp_min(0.2)
        ).sum(1)
    else:
        z = model(x, values, mask)
    p = (ray * z[:, None]) @ T[:3, :3].T + T[:3, 3]
    xy = p[:, :2] / p[:, 2:].clamp_min(0.2)
    u, v = xy.T
    d = 1 / p[:, 2].clamp_min(0.2)
    zero = torch.zeros_like(u)
    J = torch.stack(
        (-u * v, 1 + u * u, -v, d, zero, -u * d, -1 - v * v, u * v, u, zero, d, -v * d),
        dim=1,
    ).reshape(-1, 2, 6)
    r = xy - uv
    w = (1 / (1 + (r.detach() / 0.015).square().sum(1))).clamp_min(0.02)
    A = J.reshape(-1, 6)
    Aw = (J * w[:, None, None]).reshape(-1, 6)
    H = Aw.T @ A / len(z)
    g = Aw.T @ r.reshape(-1) / len(z)
    step = torch.linalg.solve(H + torch.eye(6) * 1e-4, -g)
    geom = F.smooth_l1_loss(torch.log(z), torch.log(target), beta=0.04)
    pose = step[:3].norm() + step[3:].norm()
    return geom + 0.3 * pose, (z - target).abs().mean(), pose


def main(out):
    torch.set_num_threads(1)
    torch.manual_seed(721)
    sets = {}
    buildings = {}
    root = ROOT / "runs/estimated/events"
    for split in ("train", "dev", "test", "hmtest"):
        sets[split] = [s for d in sorted(root.glob(split + "_*")) for s in samples(d)]
        buildings[split] = sorted({s for s, _ in sets[split]})
    assert all(
        set(buildings[a]).isdisjoint(buildings[b])
        for a in buildings
        for b in buildings
        if a != b
    )
    model = Reader()
    optim = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.001)
    best = float("inf")
    out.mkdir(exist_ok=True, parents=True)
    for epoch in range(45):
        for i in torch.randperm(len(sets["train"])).tolist():
            optim.zero_grad()
            objective(model, sets["train"][i][1])[0].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        with torch.no_grad():
            dev = np.mean([float(objective(model, p)[0]) for _, p in sets["dev"]])
        if dev < best:
            best = float(dev)
            best_epoch = epoch
            torch.save(model.state_dict(), out / "reader.pt")
    model.load_state_dict(torch.load(out / "reader.pt", weights_only=True))
    result = {}
    with torch.no_grad():
        for split, records in sets.items():
            result[split] = {}
            for mode in ("base", "uniform", "trained"):
                grouped = {s: [] for s in buildings[split]}
                for s, p in records:
                    grouped[s].append([float(v) for v in objective(model, p, mode)[1:]])
                result[split][mode] = np.mean(
                    [np.mean(v, 0) for v in grouped.values()], 0
                ).tolist()
    (out / "training.json").write_text(
        json.dumps(
            dict(
                parameters=sum(v.numel() for v in model.parameters()),
                selected_epoch=best_epoch,
                validation_objective=best,
                buildings=buildings,
                examples={k: len(v) for k, v in sets.items()},
                metrics=result,
                metrics_order=["depth_MAE_m_on_overlap", "one_step_pose_m_plus_rad"],
            ),
            indent=2,
        )
    )
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.out)
