"""Differentiable, closed-form local adaptation with fixed-pose causal measurement routing."""

import argparse
import copy
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FIELDS = (
    "x",
    "cell",
    "base",
    "explicit",
    "blend",
    "dot",
    "dotw",
    "uv",
    "z",
    "explicit_flow",
    "blend_flow",
    "explicit_teacher",
    "blend_teacher",
)


def rows(data, *names):
    return {
        key: torch.cat([data[f"{name}_{key}"] for name in names])
        for key in FIELDS
        if f"{names[0]}_{key}" in data
    }


def read_data(root):
    by_split = {}
    for e in sorted(root.iterdir()):
        meta = json.loads((e / "event.json").read_text())
        with np.load(e / "input.npz") as inp, np.load(e / "score.npz") as score:
            data = {k: torch.from_numpy(np.array(inp[k])) for k in inp.files}
            targets = {k: torch.from_numpy(np.array(score[k])) for k in score.files}
        by_split.setdefault(meta["split"], []).append((e.name, data, targets))
    groups = [
        {name.split("_")[1] for name, _, _ in group} for group in by_split.values()
    ]
    assert sum(map(len, groups)) == len(set.union(*groups)), (
        "scene leakage across partitions"
    )
    return by_split


class Reader(nn.Module):
    def __init__(self, dim=36, rank=8):
        super().__init__()
        self.basis = nn.Sequential(
            nn.Linear(dim, 32), nn.SiLU(), nn.Linear(32, rank - 1)
        )
        self.log_ridge = nn.Parameter(torch.tensor(1.0))

    def keys(self, x, scalar=False):
        constant = torch.ones_like(x[:, :1])
        return (
            constant
            if scalar
            else torch.cat([constant, torch.tanh(self.basis(x))], dim=1)
        )


class HierarchicalReader(Reader):
    def __init__(self, dim=36, rank=8):
        super().__init__(dim, rank)
        self.log_local_ridge = nn.Parameter(torch.tensor(12.0))


def build_reader(arm):
    return HierarchicalReader() if arm == "hierarchical" else Reader()


def solve(model, support, n, scalar=False, global_memory=False, hierarchical=False):
    """Exact ridge solution per visible cell. Last sentinel is always a zero read."""
    k = model.keys(support["x"], scalar)
    idx = support["cell"].long()
    base = support["base"]
    y = torch.log(support["z"].clamp_min(0.01) / base)
    use = (idx < n) & (y.abs() < 0.65) & torch.isfinite(y)
    ids = idx[use]
    if global_memory:
        ids = torch.zeros_like(ids)
    k, y, weight = k[use], y[use], support["weight"][use]
    rank = k.shape[1]
    groups = 1 if global_memory else n
    precision = k.new_zeros(groups, rank, rank)
    info = k.new_zeros(groups, rank)
    precision = precision.index_add(
        0, ids, k[:, :, None] * k[:, None, :] * weight[:, None, None]
    )
    info = info.index_add(0, ids, k * (weight * y)[:, None])
    identity = torch.eye(rank, device=k.device, dtype=k.dtype)
    global_prior = F.softplus(model.log_ridge)
    if hierarchical:
        local_prior = F.softplus(model.log_local_ridge)
        local_precision = precision + local_prior * identity
        # Eliminate the local codes and solve exactly for the shared systematic component.
        projected = torch.linalg.solve(
            local_precision, torch.cat([precision, info.unsqueeze(-1)], dim=-1)
        )
        system = global_prior * identity + local_prior * projected[:, :, :rank].sum(0)
        shared = torch.linalg.solve(system, local_prior * projected[:, :, rank].sum(0))
        local = torch.linalg.solve(
            local_precision, (info - (precision @ shared)).unsqueeze(-1)
        ).squeeze(-1)
        coeff = shared + local
    else:
        coeff = torch.linalg.solve(
            precision + global_prior * identity, info.unsqueeze(-1)
        ).squeeze(-1)
    if global_memory:
        coeff = coeff.expand(n, -1)
    return F.pad(coeff, (0, 0, 0, 1))


def residual(model, row, theta, scalar=False):
    k = model.keys(row["x"], scalar)
    return (k * theta[row["cell"].long()]).sum(1).clamp(-0.5, 0.5)


def surface(row, arm):
    method = arm.removeprefix("explicit-")
    if method in ("flow", "teacher"):
        return row["explicit_" + method], row["blend_" + method]
    return row["explicit"], row["blend"]


def query(model, row, theta, scalar=False, arm="lidar"):
    change = 0 if theta is None else residual(model, row, theta, scalar)
    explicit, blend = surface(row, arm)
    log_z = (1 - blend) * (row["base"].log() + change) + blend * explicit.log()
    return log_z.exp()


def prediction(model, row, theta, arm):
    if arm == "prior":
        return row["base"]
    if arm == "points":
        return (
            (1 - row["dotw"]) * row["base"].log() + row["dotw"] * row["dot"].log()
        ).exp()
    return query(model, row, theta, arm in ("scalar", "global-scale"), arm)


def adapt(model, data, arm):
    if arm in ("prior", "points", "explicit", "explicit-flow", "explicit-teacher"):
        return None, False
    n = int(data["n"])
    support = rows(data, "write3", "write4")
    support["weight"] = torch.ones_like(support["z"])
    if arm in ("flow", "teacher"):
        more = rows(data, arm + "3", arm + "4")
        more["weight"] = torch.full_like(more["z"], 0.25)
        support = {key: torch.cat([v, more[key]]) for key, v in support.items()}
    scalar = arm in ("scalar", "global-scale")
    raw = solve(
        model,
        support,
        n,
        scalar,
        arm in ("shared", "global-scale"),
        arm == "hierarchical",
    )
    check = rows(data, "check3", "check4")
    change = residual(model, check, raw, scalar)
    target = (check["z"] / check["base"]).clamp_min(0.001).log()
    valid = (target.abs() < 0.65) & (check["cell"] < n)
    delta = (target - change).abs() - target.abs()
    ok = torch.sum(delta[valid]).detach() <= 0 if valid.any() else False
    return (raw if ok else raw * 0), bool(ok)


def qloss(model, data, target, arm):
    theta, _ = adapt(model, data, arm)
    total = 0
    for name in ("C", "D"):
        row = rows(data, name)
        pred = query(model, row, theta, arm in ("scalar", "global-scale"), arm)
        truth = target[name]
        valid = (truth > 0.25) & (truth < 12)
        if not valid.any():
            continue
        if name == "C":
            loss = F.smooth_l1_loss(
                pred[valid].log(), truth[valid].log(), beta=0.06, reduction="none"
            )
            total = total + ((1 - 0.6 * row["blend"][valid]) * loss).mean()
        else:
            # Preserve performance away from the write without assuming every D pixel is disjoint.
            baseline = query(model, row, None, arm=arm)
            decay = (pred[valid].log() - baseline[valid].log()).abs()
            total = total + 0.1 * decay.mean()
    return total


def pnp(row, depth, data, target):
    uv = row["uv"].numpy().astype(float)
    dst = data["pose_query_uv"].numpy().astype(float)
    if len(uv) < 8:
        return None
    K = data["K"].numpy()
    z = depth.numpy()
    xyz = (np.c_[uv, np.ones(len(uv))] @ np.linalg.inv(K).T) * z[:, None]
    cv2.setRNGSeed(2468)
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz,
        dst,
        K,
        None,
        iterationsCount=150,
        reprojectionError=2.0,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 8:
        return None
    rot = cv2.Rodrigues(r)[0]
    truth = (
        np.linalg.inv(target["pose_C"].numpy())
        @ target.get("pose_B", data["pose_B"]).numpy()
    )
    center = -rot.T @ t.ravel()
    truthcenter = -truth[:3, :3].T @ truth[:3, 3]
    angle = np.arccos(np.clip((np.trace(rot.T @ truth[:3, :3]) - 1) / 2, -1, 1))
    return dict(
        translation_m=float(np.linalg.norm(center - truthcenter)),
        rotation_deg=float(np.degrees(angle)),
        matches=len(uv),
        inliers=len(inliers),
    )


def evaluate(model, samples, arms):
    result = []
    with torch.no_grad():
        for event, data, target in samples:
            for arm in arms:
                start = time.perf_counter()
                theta, accepted = adapt(model, data, arm)
                item = {
                    "event": event,
                    "arm": arm,
                    "accepted": accepted,
                    "update_ms": (time.perf_counter() - start) * 1000,
                }
                for name in ("C", "D"):
                    q = rows(data, name)
                    pred = prediction(model, q, theta, arm)
                    truth = target[name]
                    masks = {name: (truth > 0.25) & (truth < 12)}
                    if name == "C":
                        masks["C_sparse"] = masks[name] & (q["blend"] < 0.05)
                        masks["C_sparse_addressed"] = masks["C_sparse"] & (
                            q["cell"] < int(data["n"])
                        )
                        masks["C_sparse_unaddressed"] = masks["C_sparse"] & (
                            q["cell"] == int(data["n"])
                        )
                        item["C_addressed_fraction"] = float(
                            (q["cell"] < int(data["n"])).float().mean()
                        )
                    for label, mask in masks.items():
                        item[label + "_mae_m"] = (
                            float((truth[mask] - pred[mask]).abs().mean())
                            if mask.any()
                            else None
                        )
                        item[label + "_count"] = int(mask.sum())
                q = rows(data, "pose")
                d = prediction(model, q, theta, arm)
                item["localization"] = pnp(q, d, data, target)
                result.append(item)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prepared", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--seed", type=int, default=617)
    p.add_argument(
        "--fit",
        choices=[
            "scalar",
            "shared",
            "lidar",
            "flow",
            "teacher",
            "global-scale",
            "hierarchical",
        ],
        default="lidar",
    )
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    groups = read_data(args.prepared)
    model = build_reader(args.fit)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    trace = []
    best = None
    best_loss = float("inf")
    for epoch in range(args.epochs):
        model.train()
        losses = []
        order = groups["train"].copy()
        random.shuffle(order)
        for _, data, target in order:
            opt.zero_grad()
            loss = qloss(model, data, target, args.fit)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        model.eval()
        with torch.no_grad():
            val = np.mean(
                [qloss(model, d, t, args.fit).item() for _, d, t in groups["dev"]]
            )
        trace.append(
            dict(epoch=epoch + 1, train=float(np.mean(losses)), dev=float(val))
        )
        if val < best_loss:
            best_loss = val
            best = copy.deepcopy(model.state_dict())
    model.load_state_dict(best)
    torch.save(best, args.output / "reader.pt")
    arms = [
        "prior",
        "points",
        "explicit",
        "scalar",
        "shared",
        "lidar",
        "explicit-flow",
        "flow",
    ]
    if "teacher3_x" in groups["train"][0][1]:
        arms += ["explicit-teacher", "teacher"]
    if args.fit in ("global-scale", "hierarchical"):
        arms = ["explicit", args.fit]
    items = evaluate(
        model, [v for split, ss in groups.items() if split != "train" for v in ss], arms
    )
    # prior does not use any measurement update; report zero update cost.
    for item in items:
        if item["arm"] == "prior":
            item.update(accepted=False, update_ms=0)
    (args.output / "results.json").write_text(
        json.dumps(
            dict(
                seed=args.seed,
                fit=args.fit,
                trace=trace,
                checkpoint_epoch=min(trace, key=lambda x: x["dev"])["epoch"],
                events=items,
            ),
            indent=2,
            allow_nan=False,
        )
    )
    for split in ("dev", "test", "hmtest"):
        for arm in arms:
            rows0 = [
                k
                for k in items
                if k["event"].startswith(split + "_") and k["arm"] == arm
            ]
            if rows0:
                print(
                    split,
                    arm,
                    len(rows0),
                    round(float(np.mean([k["C_mae_m"] for k in rows0])), 6),
                )


if __name__ == "__main__":
    main()
