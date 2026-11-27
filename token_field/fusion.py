"""Covariance-whitened degeneracy and left-increment pose estimation."""
import torch
from torch import nn
from .se3 import hat, se3_exp, se3_inv, transform_points


def extract_weak_subspace(H_lio, P_imu, threshold=1.0):
    """Columns of D are orthonormal in the inverse-covariance metric."""
    S = torch.linalg.cholesky(P_imu)
    H = S.T @ H_lio @ S
    values, U = torch.linalg.eigh((H + H.T) * .5)
    return values, U, S @ U[:, values < threshold]


def motion_jacobian(x):
    eye = torch.eye(3, dtype=x.dtype, device=x.device).expand(len(x), 3, 3)
    return torch.cat((eye, -hat(x)), dim=-1)


def project(x, K):
    """Pinhole pixels and d(pixel)/d(camera point). Caller filters depth."""
    q = x @ K.T
    uv = q[:, :2] / q[:, 2:]
    return uv, (K[:2] - uv[:, :, None] * K[2]) / q[:, 2:, None]


class DifferentiablePoseSolver(nn.Module):

    def __init__(self, iterations=3, damping=1e-4):
        super().__init__()
        self.iterations = iterations
        self.damping = damping

    def forward(self,
                pose,
                *,
                decoder=None,
                submap=None,
                lidar=None,
                rgb=None,
                weak_basis=None,
                P_rel=None,
                lidar_sigma=1.,
                pixel_sigma=1.):
        """pose maps sensor to world. RGB tuple contains world points, observed
        pixels and intrinsics in the co-located camera frame. P_rel regularizes
        each proposed left increment. Caller may supply a calibrated camera pose.
        """
        eye = torch.eye(6, dtype=pose.dtype, device=pose.device)
        D = eye if weak_basis is None else weak_basis
        if D.shape[1] == 0:
            return pose
        reg = self.damping * eye
        if P_rel is not None:
            reg = reg + torch.linalg.solve(P_rel, eye)
        for _ in range(self.iterations):
            jac, res = [], []
            if lidar is not None:
                x = transform_points(pose, lidar)
                y = transform_points(se3_inv(submap.anchor), x)
                field = decoder(submap, y)
                n = field.gradient @ submap.anchor[:3, :3].T
                J = (n[:, None] @ motion_jacobian(x)).squeeze(1)
                jac.append(J[field.valid_mask] / lidar_sigma)
                res.append(field.sdf[field.valid_mask] / lidar_sigma)
            if rgb is not None:
                world, uv, K = rgb
                cam = transform_points(se3_inv(pose), world)
                ok = cam[:, 2] > 1e-6
                pix, dproj = project(cam[ok], K)
                J = -dproj @ pose[:3, :3].T @ motion_jacobian(world[ok])
                jac.append(J.reshape(-1, 6) / pixel_sigma)
                res.append((pix - uv[ok]).reshape(-1) / pixel_sigma)
            if not jac:
                return pose
            J, r = torch.cat(jac) @ D, torch.cat(res)
            a = torch.linalg.solve(J.T @ J + D.T @ reg @ D, -J.T @ r)
            pose = se3_exp(D @ a) @ pose
        return pose
