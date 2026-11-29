"""Immutable FP32 losses. A single scale per RGB clip is used only inside the loss."""

import math
import torch
from torch import nn
import torch.nn.functional as F

from .model import rays


def so3_geodesic_angle_atan2(R_pred, R_gt):
    rel = R_pred.float().transpose(-2, -1) @ R_gt.float()
    skew = torch.stack(
        (
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ),
        -1,
    )
    return torch.atan2(skew.norm(dim=-1), rel.diagonal(dim1=-2, dim2=-1).sum(-1) - 1)


def rotation_huber(pred, target):
    with torch.autocast(pred.device.type, enabled=False):
        angle = so3_geodesic_angle_atan2(pred, target)
        return F.smooth_l1_loss(
            angle, torch.zeros_like(angle), reduction="none", beta=math.pi / 180
        )


def masked_mean(x, mask):
    weight = mask.to(x.dtype).expand_as(x)
    return torch.where(mask, x, 0.0).sum() / weight.sum().clamp_min(1.0)


def relative(poses, i, j):
    R = poses[:, i, :3, :3].transpose(-1, -2)
    return R @ poses[:, j, :3, :3], (
        R @ (poses[:, j, :3, 3] - poses[:, i, :3, 3]).unsqueeze(-1)
    ).squeeze(-1)


def pose_loss(pred, truth, scale):
    n = pred.shape[1]
    i, j = torch.triu_indices(n, n, 1, device=pred.device)
    ok = j - i <= 11
    i, j = i[ok], j[ok]
    pR, pt = relative(pred, i, j)
    gR, gt = relative(truth, i, j)
    weight = (j - i).float().pow(0.75)
    weight = weight / weight.sum().clamp_min(1)
    err = F.smooth_l1_loss(pt * scale[:, None, None], gt, reduction="none").sum(-1) / (
        1 + gt.norm(dim=-1)
    )
    return (err * weight).sum(1).mean(), (rotation_huber(pR, gR) * weight).sum(1).mean()


def normal_loss(p, g, z, valid, include):
    def normal(x):
        c = x[:, :, :-1, :-1]
        return torch.linalg.cross(x[:, :, 1:, :-1] - c, x[:, :, :-1, 1:] - c, dim=-1)

    c = z[:, :, :-1, :-1]
    smooth = (
        valid[:, :, :-1, :-1]
        & valid[:, :, 1:, :-1]
        & valid[:, :, :-1, 1:]
        & ((z[:, :, 1:, :-1] - c).abs() <= 0.03 * c)
        & ((z[:, :, :-1, 1:] - c).abs() <= 0.03 * c)
    )
    pn, gn = normal(p), normal(g)
    ok = (
        smooth
        & (gn.norm(dim=-1) > 1e-8)
        & (pn.norm(dim=-1) > 1e-8)
        & include[:, None, None, None]
    )
    pn, gn = F.normalize(pn, dim=-1), F.normalize(gn, dim=-1)
    sine = torch.linalg.cross(pn, gn, dim=-1).norm(dim=-1)
    cosine = torch.where(ok, (pn * gn).sum(-1), 1.0)
    return masked_mean(torch.atan2(sine, cosine), ok)


class MetricSLAMLoss(nn.Module):
    def forward(self, pred, gt, packet):
        zgt = gt["depth"].float()
        valid = (zgt > 1e-3) & torch.isfinite(zgt)
        z = torch.where(valid, zgt, 1.0)
        xy = rays(gt["K"].float(), *z.shape[-2:])
        points = torch.cat((xy * z[..., None], z[..., None]), -1)
        zm = pred["z_m"][..., 0].float().clamp_min(1e-12)
        active = (packet.lidar_valid > 0.5).any(dim=1)
        dims = (1, 2, 3)
        log_scale = torch.where(valid, z.log() - zm.log(), 0.0).sum(dims) / valid.sum(
            dims
        ).clamp_min(1)
        factor = torch.where(active, 1.0, log_scale.detach().exp())
        scaled = pred["local_points"].float() * factor[:, None, None, None, None]
        dlog = zm.log() + factor.log()[:, None, None, None] - z.log()
        terms = {
            "logz": masked_mean(
                F.smooth_l1_loss(dlog, torch.zeros_like(dlog), reduction="none"), valid
            ),
            "pts": masked_mean(
                (scaled - points).abs().sum(-1) / z.clamp_min(0.5), valid
            ),
            "ray": masked_mean(
                (pred["xy"] - xy).abs().sum(-1), packet.has_K[..., None, None].bool()
            ),
            "normal": normal_loss(scaled, points, z, valid, ~gt["arkit"].bool()),
        }
        terms["pose_t"], terms["pose_r"] = pose_loss(
            pred["camera_poses"], gt["poses"].float(), factor
        )
        terms["pose_r"] = 5 * terms["pose_r"]
        return sum(terms.values()), terms


def distillation(pred, teacher, *, first=1):
    adj = pred["adj_rel_poses"][:, first:]
    target = teacher["adj_rel_poses"][:, first:].detach()
    t = target[..., :3, 3]
    dt = (adj[..., :3, 3] - t).abs().sum(-1) / (0.1 + t.norm(dim=-1))
    return {
        "D_log": (pred["l_theta"] - teacher["l_theta"].detach()).abs().mean(),
        "D_xy": (pred["xy"] - teacher["xy"].detach()).abs().mean(),
        "4D_t": 4 * dt.mean(),
        "5H_teacher": 5 * rotation_huber(adj[..., :3, :3], target[..., :3, :3]).mean(),
        "2A": 2
        * (
            pred["a_t"].square()
            + pred["s_pose"].square()
            + pred["dt_res"].square().sum(-1)
        ).mean(),
    }


def twin_terms(base, twin, depth, gamma):
    delta = (
        twin["z_m"][..., 0].clamp_min(1e-12).log()
        - base["z_m"][..., 0].clamp_min(1e-12).log()
        - gamma.log()[:, None, None, None]
    )
    t = base["adj_rel_poses"][:, 1:, :3, 3] * gamma[:, None, None]
    tt = twin["adj_rel_poses"][:, 1:, :3, 3]
    return dict(
        twin_z=masked_mean(delta.abs(), (depth > 1e-3) & torch.isfinite(depth)),
        twin_t=((tt - t).abs().sum(-1) / (0.1 + t.norm(dim=-1))).mean(),
    )
