"""B sensor losses and a PIN spatial address table, independent of C evaluation."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F
from stream import ROOT

import sys

sys.path.insert(0, str(ROOT))
from prepare import CELL, RADIUS, front_samples, world, unproject, keypoints_for_pose


class Address:
    def __init__(self, pins, origin):
        self.tree = cKDTree(pins)
        coords = np.floor(((pins - origin[:3, 3]) @ origin[:3, :3]) / CELL).astype(int)
        unique, self.ids = np.unique(coords, axis=0, return_inverse=True)
        self.count = len(unique)

    def patches(self, depth, K, pose):
        h, w = depth.shape
        v, u = np.mgrid[7:h:14, 7:w:14]
        uv = np.c_[u.ravel(), v.ravel()]
        points = world(unproject(uv, depth[v, u].numpy().ravel(), K), pose)
        dist, near = self.tree.query(points)
        return torch.from_numpy(np.where(dist <= RADIUS, self.ids[near], self.count))


def fixed_ray_split(uv):
    coords = np.rint(uv).astype(np.int64)
    return ((coords[:, 0] * 73856093) ^ (coords[:, 1] * 19349663)) % 5 == 0


def sample(field, uv):
    h, w = field.shape[-2:]
    grid = uv * uv.new_tensor([2 / (w - 1), 2 / (h - 1)]) - 1
    return F.grid_sample(
        field[None],
        grid[None, None],
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[0, :, 0].T


class BMeasurements:
    def __init__(self, frames, K, poses, scan, scale):
        # frames and poses stop at B1. C is absent from this interface.
        assert len(frames) == len(poses) == 5
        target = 4

        def ft(x):
            return torch.as_tensor(x, dtype=torch.float32)

        self.scale = scale
        self.K = ft(K)
        uv, z = front_samples(scan, K, frames[target].shape[:2])
        good = (z > 0.7) & (z < 25)
        self.uv, self.range = ft(uv[good]), ft(z[good])
        self.lidar_hold = torch.from_numpy(fixed_ray_split(uv[good]))
        colors = [ft(x).permute(2, 0, 1) / 255 for x in frames]
        self.pairs = []
        for a in (0, 3):
            bxy, axy = keypoints_for_pose(frames[target], frames[a])
            T = np.linalg.inv(poses[a]) @ poses[target]
            # Reject matches inconsistent with the estimated epipolar line.
            rays = unproject(bxy, np.ones(len(bxy)), K)
            trans = T[:3, 3]
            line = np.cross(trans, rays @ T[:3, :3].T) @ np.linalg.inv(K)
            err = np.abs((line * np.c_[axy, np.ones(len(axy))]).sum(1)) / np.maximum(
                np.linalg.norm(line[:, :2], axis=1), 1e-10
            )
            keep = err < 2.5
            if keep.sum() < 5:
                continue
            uv, rxy = ft(bxy[keep]), ft(axy[keep])
            self.pairs.append(
                (
                    uv,
                    rxy,
                    ft(rays[keep]),
                    ft(T),
                    colors[a],
                    sample(colors[target], uv),
                    torch.from_numpy(fixed_ray_split(bxy[keep])),
                )
            )
        assert self.pairs and self.lidar_hold.sum() > 0

    def losses(self, z, hold=False):
        z = z * self.scale
        m = self.lidar_hold == hold
        pred = sample(z[None], self.uv[m])[:, 0].clamp_min(0.01)
        lidar = F.smooth_l1_loss(pred.log(), self.range[m].log(), beta=0.08)
        pixels = []
        colors = []
        for uv, rxy, r, T, src, target, test in self.pairs:
            use = test == hold
            if not use.any():
                continue
            dist = sample(z[None], uv[use])[:, 0]
            xyz = (r[use] * dist[:, None]) @ T[:3, :3].T + T[:3, 3]
            q = xyz @ self.K.T
            xy = q[:, :2] / q[:, 2, None].clamp_min(0.1)
            # Measured correspondences supervise reprojection; warped RGB supplies a color residual.
            err = (xy - rxy[use]) / 25.0
            pixels.append(
                F.smooth_l1_loss(
                    err, torch.zeros_like(err), beta=0.08, reduction="none"
                )
                .mean(1)
                .clamp_max(2.0)
            )
            colors.append((sample(src, xy) - target[use]).abs().mean(1).clamp_max(0.5))
        if not pixels:
            raise ValueError("Empty RGB split")
        rgb = torch.cat(pixels).mean() + 0.5 * torch.cat(colors).mean()
        return lidar, rgb
