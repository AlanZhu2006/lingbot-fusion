"""A/B-only image correspondences, optional SLAM-Former initialization, metric triangulation."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party/SLAM-Former/src"))


def load_teacher(path):
    from slamformer.models.slamformer import SLAMFormer

    ck = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    state = {k.removeprefix("module."): v for k, v in ck.get("model", ck).items()}
    m = SLAMFormer(use_conv_head=True).eval()
    missing, extra = m.load_state_dict(state, strict=False)
    if missing:
        raise RuntimeError(f"missing SLAM-Former tensors: {missing[:10]}")
    print("teacher loaded; extra tensors", len(extra), flush=True)
    return m.cuda().requires_grad_(False)


def teacher_geometry(model, rgb):
    if hasattr(model, "fkv"):
        del model.fkv
    model._prune_idx_cache = None
    model._prune_idx_cache_N = 0
    model._prune_idx_cache_hw = None
    # Match the recommended 518 long side; camera-plane coordinates are resized back below.
    imgs = torch.from_numpy(rgb[[0, 1, 3, 4]]).permute(0, 3, 1, 2).float().cuda() / 255
    imgs = torch.nn.functional.interpolate(
        imgs, size=(392, 518), mode="bilinear", align_corners=False
    )
    first = model.frontendT(imgs[:2])
    features = [first, model.frontendT(imgs[2]), model.frontendT(imgs[3])]
    q = model.extract(model.backendT(torch.cat(features, dim=0)))
    local = q["local_points"][0].float().cpu().numpy()
    local = np.stack([cv2.resize(x, (rgb.shape[2], rgb.shape[1])) for x in local])
    return local, q["camera_poses"][0].float().cpu().numpy()


def project(points, K):
    h = points @ K.T
    return h[:, :2] / np.maximum(h[:, 2:], 1e-6)


def initial_matches(src, dst, proposal):
    p = cv2.goodFeaturesToTrack(src, 600, 0.01, 4)
    if p is None:
        return np.empty((0, 2)), np.empty((0, 2))
    if proposal is None:
        init = None
    else:
        pts, relative, K = proposal
        xy = p[:, 0].round().astype(int)
        xyz = pts[xy[:, 1], xy[:, 0]] @ relative[:3, :3].T + relative[:3, 3]
        uv = project(xyz, K)
        h, w = src.shape
        use = (
            (xyz[:, 2] > 0)
            & (uv[:, 0] >= 2)
            & (uv[:, 0] < w - 2)
            & (uv[:, 1] >= 2)
            & (uv[:, 1] < h - 2)
        )
        p = p[use]
        if not len(p):
            return np.empty((0, 2)), np.empty((0, 2))
        init = uv[use, None].astype("f4")
    flag = 0 if init is None else cv2.OPTFLOW_USE_INITIAL_FLOW
    q, ok, err = cv2.calcOpticalFlowPyrLK(
        src, dst, p, init, flags=flag, winSize=(19, 19), maxLevel=3
    )
    back, valid, _ = cv2.calcOpticalFlowPyrLK(
        dst,
        src,
        q,
        p.copy(),
        flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
        winSize=(19, 19),
        maxLevel=3,
    )
    h, w = src.shape
    m = (
        ok.ravel().astype(bool)
        & valid.ravel().astype(bool)
        & (err.ravel() < 18)
        & (np.linalg.norm(back - p, axis=2).ravel() < 1)
    )
    m &= (
        (q[:, 0, 0] > 1)
        & (q[:, 0, 0] < w - 2)
        & (q[:, 0, 1] > 1)
        & (q[:, 0, 1] < h - 2)
    )
    return p[m, 0].astype(float), q[m, 0].astype(float)


def triangulate(p, q, T, K):
    if not len(p):
        return np.empty((0, 3))
    X = cv2.triangulatePoints(K @ np.eye(3, 4), K @ T[:3], p.T, q.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        X = X[:, :3] / X[:, 3:]
    Y = X @ T[:3, :3].T + T[:3, 3]
    residual = np.maximum(
        np.linalg.norm(project(X, K) - p, axis=1),
        np.linalg.norm(project(Y, K) - q, axis=1),
    )
    rays1 = np.c_[p, np.ones(len(p))] @ np.linalg.inv(K).T @ T[:3, :3].T
    rays2 = np.c_[q, np.ones(len(q))] @ np.linalg.inv(K).T
    cosine = (rays1 * rays2).sum(1) / (
        np.linalg.norm(rays1, axis=1) * np.linalg.norm(rays2, axis=1)
    )
    use = (
        (X[:, 2] > 0.3)
        & (X[:, 2] < 14)
        & (Y[:, 2] > 0.3)
        & (residual < 1)
        & (cosine < np.cos(np.deg2rad(2)))
    )
    return np.c_[p[use], X[use, 2]].astype("f4")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("events", type=Path)
    p.add_argument("output", type=Path)
    provenance = p.add_mutually_exclusive_group()
    provenance.add_argument("--teacher", action="store_true")
    provenance.add_argument("--matches", type=Path)
    p.add_argument("--weights", type=Path, default=ROOT / "weights/V1.1.pth")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    teacher = load_teacher(args.weights) if args.teacher else None
    cv2.setNumThreads(1)
    for event in sorted(args.events.iterdir()):
        out = args.output / (event.name + ".npz")
        if out.exists():
            continue
        data = np.load(event / "observations.npz")
        rgb, T, K = data["rgb"], data["poses"], data["K"]
        with torch.inference_mode():
            geometry = teacher_geometry(teacher, rgb) if teacher else None
        rows = {}
        for ib, b in enumerate((3, 4), 2):
            a = ib - 2
            prop = None
            if geometry is not None:
                xyz, cams = geometry
                prop = (xyz[ib], np.linalg.inv(cams[a]) @ cams[ib], K)
            source = cv2.cvtColor(rgb[b], cv2.COLOR_RGB2GRAY)
            target = cv2.cvtColor(rgb[a], cv2.COLOR_RGB2GRAY)
            if args.matches:
                with np.load(args.matches / out.name) as stored:
                    x, y = stored["source" + str(b)], stored["target" + str(b)]
            else:
                x, y = initial_matches(source, target, prop)
            rows["source" + str(b)], rows["target" + str(b)] = x, y
            rows[str(b)] = triangulate(x, y, np.linalg.inv(T[a]) @ T[b], K)
        np.savez_compressed(out, **rows)
        print(event.name, [len(x) for x in rows.values()], flush=True)


if __name__ == "__main__":
    main()
