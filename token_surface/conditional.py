"""Pose-conditioned, occlusion-aware attention over metric surfaces decoded from neighboring tokens."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare import world, front_samples, unproject  # noqa: E402


@dataclass
class View:
    z: np.ndarray
    rgb: np.ndarray
    features: np.ndarray
    scan: np.ndarray


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(9, 12), nn.SiLU(), nn.Linear(12, 1))

    def forward(self, x, z, mask):
        logits = self.score(x).squeeze(-1).masked_fill(~mask, -1e4)
        return 1 / (logits.softmax(-1) / z.clamp_min(0.2)).sum(-1)


def projected_features(tokens):
    x = torch.from_numpy(tokens[-1, -432:]).float()
    dim = x.shape[-1]
    gen = torch.Generator().manual_seed(6143)
    proj = torch.randn(dim, 32, generator=gen) / dim**0.5
    return (F.layer_norm(x, (dim,)) @ proj).reshape(18, 24, 32).numpy()


def candidates(view, neighbors, K):
    h, w = view.z.shape
    n = h * w
    y, x = np.indices((h, w))
    flat = np.c_[x.ravel(), y.ravel()]
    z0 = view.z.ravel()
    patch = (y // 14, x // 14)
    qfeat = view.features[patch].reshape(n, -1)
    col = view.rgb.reshape(n, 3).astype("f4") / 255
    vals = np.repeat(z0[:, None], 1 + len(neighbors), axis=1).astype("f4")
    feat = np.zeros((*vals.shape, 9), "f4")
    valid = np.zeros(vals.shape, bool)
    valid[:, 0] = True
    uv, zl = front_samples(view.scan, K, (h, w))
    ok = (zl > 0.7) & (zl < 30)
    if ok.any():
        d, idx = cKDTree(uv[ok]).query(flat)
        meas = zl[ok][idx]
        support = np.exp(-0.5 * (d / 2.5) ** 2).astype("f4")
    else:
        meas = z0
        support = np.zeros(n, "f4")
    feat[:, 0, 0] = 1
    feat[:, 0, 1] = 1
    for k, (src, T) in enumerate(neighbors, 1):
        pts = world(unproject(flat, src.z.ravel(), K), T)
        p = pts @ K.T
        uv = np.rint(p[:, :2] / np.maximum(p[:, 2:], 0.1)).astype(int)
        xx, yy = uv.T
        ix = np.flatnonzero(
            (pts[:, 2] > 0.7)
            & (pts[:, 2] < 30)
            & (xx >= 0)
            & (yy >= 0)
            & (xx < w)
            & (yy < h)
        )
        if not len(ix):
            continue
        targets = yy[ix] * w + xx[ix]
        order = np.lexsort((pts[ix, 2], targets))
        ordered = targets[order]
        ii = ix[order[np.r_[True, np.diff(ordered) != 0]]]
        o = yy[ii] * w + xx[ii]
        z = pts[ii, 2]
        source = src.features[(ii // w) // 14, (ii % w) // 14]
        sim = (qfeat[o] * source).sum(1) / np.maximum(
            np.linalg.norm(qfeat[o], axis=1) * np.linalg.norm(source, axis=1), 1e-6
        )
        vals[o, k] = z
        agree = np.log(np.maximum(z, 0.2) / np.maximum(z0[o], 0.2))
        valid[o, k] = abs(agree) < 0.45
        feat[o, k, 1] = sim
        feat[o, k, 2] = np.abs(col[o] - src.rgb.reshape(n, 3)[ii] / 255).mean(1)
        feat[o, k, 3] = agree
        old_ray = pts[ii] - T[:3, 3]
        new_ray = pts[ii]
        dot = (old_ray * new_ray).sum(1) / np.maximum(
            np.linalg.norm(old_ray, axis=1) * np.linalg.norm(new_ray, axis=1), 1e-8
        )
        feat[o, k, 4] = np.sqrt(np.maximum(0, 1 - np.clip(dot, -1, 1) ** 2))
        feat[o, k, 5] = np.minimum(np.linalg.norm(T[:3, 3]) / z, 1)
    feat[:, :, 6] = support[:, None]
    feat[:, :, 7] = (
        np.clip(np.log(np.maximum(vals, 0.2) / np.maximum(meas[:, None], 0.2)), -1, 1)
        * support[:, None]
    )
    feat[:, :, 8] = np.clip(np.log(np.maximum(vals, 0.2)) / 3, -1, 1)
    return feat, vals, valid


class ArchiveReader:
    """Read old maps in their latest graph frames using only already committed neighbors."""

    def __init__(self, folder, decode, K, weights):
        self.folder = folder
        self.decode = decode
        self.K = K
        self.network = Reader().eval()
        self.network.load_state_dict(
            torch.load(weights, weights_only=True, map_location="cpu")
        )

    @lru_cache(maxsize=20)
    def view(self, name):
        with np.load(self.folder / name) as f:
            return View(
                self.decode(name).xyz[:, :, 2],
                f["rgb"],
                projected_features(f["tokens"]),
                f["scan"],
            )

    def read(self, j, versions, poses, mode):
        choices = sorted(
            (k for k in versions if 0 < abs(k - j) <= 6), key=lambda k: (abs(k - j), k)
        )
        neighbors = []
        for k in choices:
            T = np.linalg.inv(poses[j]) @ poses[k]
            if np.linalg.norm(T[:3, 3]) <= 8:
                neighbors.append((versions[k], np.round(T, 7).tobytes()))
            if len(neighbors) == 2:
                break
        if not neighbors:
            return self.decode(versions[j])
        return self.refine(versions[j], tuple(neighbors), mode)

    @lru_cache(maxsize=24)
    @torch.no_grad()
    def refine(self, name, neighbors, mode):
        from registration import Surface

        base = self.view(name)
        near = [
            (self.view(n), np.frombuffer(t, dtype=np.float64).reshape(4, 4))
            for n, t in neighbors
        ]
        x, values, valid = candidates(base, near, self.K)
        if mode == "uniform":
            z = valid.sum(1) / (valid / np.maximum(values, 0.2)).sum(1)
        elif mode == "trained":
            z = self.network(*(torch.from_numpy(v) for v in (x, values, valid))).numpy()
        else:
            raise ValueError(mode)
        return Surface.decode(
            self.decode(name).frame,
            z.reshape(base.z.shape).astype("f4"),
            base.scan,
            self.K,
        )
