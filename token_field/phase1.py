"""Shared causal pipeline. C observations enter only after the B commit."""
from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.nn import functional as F
from . import (SubmapTokenField, ImplicitTokenDecoder, MetricGCA, TokenTTTUpdater,
               Evidence, DifferentiablePoseSolver, extract_weak_subspace)
from .field import accumulate
from .fusion import project
from .se3 import se3_inv, so3_log, transform_points

ARMS = {'feedforward_0step': 0, 'multimodal_ttt_1step': 1, 'multimodal_ttt_3step': 3,
        'lidar_only_ttt_3step': 3, 'shuffled_visual_3step': 3}


@dataclass
class Fork:
    initial: SubmapTokenField
    base: SubmapTokenField
    evidence: Evidence
    touched: torch.Tensor
    replay_d: torch.Tensor


def fit_cells(points, normals, desc):
    h = .10
    vox, idx, count = (points/h).floor().long().unique(dim=0, return_inverse=True,
                                                        return_counts=True)
    centers = (vox.float() + .5) * h
    k = len(centers)
    n = F.normalize(accumulate(normals, idx, k), dim=-1)
    bias = ((centers[idx] - points) * n[idx]).sum(-1)
    z = points.new_zeros(k, 64)
    z[:, 0] = accumulate(bias, idx, k) / (h * count)
    z[:, 1:4] = n
    z[:, 16:48] = F.normalize(accumulate(desc, idx, k), dim=-1)
    return vox, z, count, idx


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = ImplicitTokenDecoder()
        self.gca = MetricGCA()
        self.update = TokenTTTUpdater(eta=.72, damping=.012)
        self.pose_solver = DifferentiablePoseSolver(iterations=2, damping=.01)
        # Affine metric basis and observed descriptors give a physical cold start.
        with torch.no_grad():
            self.decoder.U.copy_(torch.eye(16, 64))
            head = self.decoder.descriptor_head
            head.weight.zero_()
            head.bias.zero_()
            head.weight[:, 16:48].copy_(torch.eye(32))

    def prepare(self, ep):
        a, b, old = ep.a, ep.b, ep.old
        ap, an = ep.rings_a
        bp, bn = ep.rings_b
        def zeros(p):
            return p.new_zeros(len(p), 32)
        av, az, ac, _ = fit_cells(torch.cat((a.points, old.points, ap)),
                                  torch.cat((a.normals, old.normals, an)),
                                  torch.cat((a.desc, old.desc, zeros(ap))))
        anchor = torch.eye(4, device=az.device)
        support = torch.stack((ac, torch.ones_like(ac)), 1).float()
        initial = SubmapTokenField(anchor, (av.float()+.5)*.1, .1, az, support)
        old_sdf = self.decoder.sdf(initial, old.points)[0].detach()
        b_points, b_normals = torch.cat((b.points, bp)), torch.cat((b.normals, bn))
        bv, bz, bc, edges = fit_cells(b_points, b_normals, zeros(b_points))
        all_v, ids = torch.cat((av, bv)).unique(dim=0, return_inverse=True)
        ia, ib = ids.split((len(av), len(bv)))
        # Existing cells start from A. B-created cells start from their measured plane.
        z = az.new_zeros(len(all_v), 64).index_copy(0, ib, bz + self.gca.empty).index_copy(0, ia, az)
        count = ac.new_zeros(len(all_v)).index_add(0, ia, ac).index_add(0, ib, bc)
        centers = (all_v.float()+.5)*.1
        imu = (b.pose @ se3_inv(a.pose))[:3].reshape(1, 12)
        views = F.normalize(b.pose[:3, 3] - b_points, dim=-1)
        lidar = torch.cat(((b_points - centers[ib[edges]])/.1, b_normals, views,
                           b_points - b.pose[:3, 3]), 1)
        local = self.gca(z[ib], imu, rgb=(b.features, edges[:len(b.points)]),
                         lidar=(lidar, edges))
        z = z.index_copy(0, ib, local)
        base = SubmapTokenField(anchor, centers, .1, z, torch.stack((count, count>0), 1).float())
        # Thin measured returns for the inner GN equations. GCA receives the full scan.
        y, n = b_points[::3], b_normals[::3]
        offset = torch.where(torch.arange(len(y), device=y.device) % 2 == 0, .035, -.035)
        photo = slice(None, None, 3)
        stereo = torch.where(b.stereo_ok)[0][::18]
        replay = a.points[::5]
        evidence = Evidence(hits=(y, .035), band=(y, n, offset, .04),
                            free=y+.055*n, eikonal=y[::3],
                            replay=(replay, self.decoder.sdf(initial, replay)[0].detach(), .08),
                            photo=(b.points[photo], -b.dirs[photo], b.rgb[photo]),
                            descriptor=(b.points[photo], b.desc[photo]),
                            reprojection=(b.pose[:3, 3].expand(len(stereo), 3), b.dirs[stereo],
                                          .1, 3.4, se3_inv(b.stereo_pose), ep.K, b.stereo_uv[stereo]),
                            weights={'reprojection': .05, 'descriptor': 1., 'photo': 1.,
                                     'eikonal': .05, 'replay': .15})
        touched = torch.cat((ib, base.neighbors(y)[1], base.neighbors(y+n*offset[:, None])[1])).unique()
        return Fork(initial, base, evidence, touched, old_sdf)

    def commit(self, fork, ep, arm):
        data = fork.evidence
        if arm == 'lidar_only_ttt_3step':
            data = replace(data, photo=None, descriptor=None, reprojection=None)
        if arm == 'shuffled_visual_3step':
            # Only the patch assignment changes; preserve RGB, calibration and all geometry.
            data = replace(data, descriptor=(data.descriptor[0], ep.b.desc[ep.permutation][::3]))
        return self.update(self.decoder, fork.base, data, fork.touched, steps=ARMS[arm])

    def landmarks(self, chart, ep):
        b = ep.b
        d = b.dirs
        # Candidate 3-D locations are decoded from the committed map along B bearings.
        o = b.pose[:3, 3].expand_as(d)
        t, hit = self.decoder.ray_first_hit(chart, o, d, .10, 3.4, steps=48)
        p = o[hit] + t[hit, None]*d[hit]
        field = self.decoder(chart, p, -d[hit])
        return p, field.descriptor, field.rgb

    def localize(self, chart, ep, lio, landmarks):
        P = torch.diag(lio.prior.new_tensor([.24, .15, .15, .07, .07, .07]).square())
        eig, _, weak = extract_weak_subspace(lio.H, P)
        p, desc, rgb = landmarks
        uv = ep.c_uv
        if len(p) and weak.shape[1]:
            proj, _ = project(transform_points(se3_inv(lio.prior), p), ep.K)
            dist = torch.cdist(uv, proj)
            valid = dist.amin(1) < 25
            # Spatial window from the odometry prior, soft patch and photometric matches.
            scores = 18 * (ep.c_desc[valid] @ desc.T) - .5*(dist[valid]/12).square()
            scores = scores - 4*torch.cdist(ep.c_rgb[valid], rgb).square()
            matches = scores.softmax(-1) @ p
            obs = (matches, uv[valid], ep.K)
        else:
            obs = None
        estimate = self.pose_solver(lio.prior, decoder=self.decoder, submap=chart,
                                    lidar=lio.cloud, rgb=obs, weak_basis=weak, P_rel=P,
                                    lidar_sigma=.035, pixel_sigma=1.5)
        return estimate, eig, weak

    def score(self, fork, chart, ep, *, controls=False):
        d = ep.ray_dirs
        o = ep.c_pose[:3, 3].expand_as(d)
        t, hits = self.decoder.ray_first_hit(chart, o, d, .1, 3.4, steps=64)
        err = (t-ep.ranges).abs()
        normal = self.decoder(chart, o[hits]+t[hits, None]*d[hits]).normal
        dot = (normal * ep.gt_normals[hits]).sum(-1).clamp(-1, 1)
        truth = self.decoder(chart, o + ep.ranges[:, None]*d)
        # SDF/normal supervision even before a sign crossing appears.
        geo = ((err*hits).mean() + (truth.sdf.abs()*truth.valid_mask).mean() +
               .02*((1-(truth.normal*ep.gt_normals).sum(-1))*truth.valid_mask).mean())
        marks = self.landmarks(chart, ep)
        estimate, eig, weak = self.localize(chart, ep, ep.weak, marks)
        if weak.shape[1] != 1:
            raise ValueError(f'scene {ep.scene_id} weak dimension {weak.shape[1]}')
        trans, rot = pose_error(estimate, ep.c_pose)
        axis = F.normalize(weak[:3, 0], dim=0)
        along = (axis * (estimate[:3, 3] - ep.c_pose[:3, 3])).sum().abs()
        forget = (self.decoder.sdf(chart, ep.old.points)[0] - fork.replay_d).abs().mean()
        losses = (geo, trans + rot, forget)
        if not controls:
            return losses
        healthy, heig, hw = self.localize(chart, ep, ep.healthy, marks)
        if hw.shape[1]:
            raise ValueError(f'scene {ep.scene_id} healthy dimension {hw.shape[1]}')
        ht, hr = pose_error(healthy, ep.c_pose)
        pt, pr = pose_error(ep.healthy.prior, ep.c_pose)
        metric = dict(range_mae_cm=err[hits].mean()*100 if hits.any() else None,
                      range_median_cm=err[hits].quantile(.5)*100 if hits.any() else None,
                      normal_deg=dot.acos().rad2deg().mean() if hits.any() else None,
                      coverage_pct=100*hits.float().mean(), weak_axis_cm=100*along,
                      translation_cm=100*trans, rotation_deg=rot.rad2deg(),
                      success_5cm_1deg_pct=100*((trans<.05) & (rot.rad2deg()<1)).float(),
                      success_10cm_2deg_pct=100*((trans<.10) & (rot.rad2deg()<2)).float(),
                      healthy_translation_cm=ht*100, healthy_rotation_deg=hr.rad2deg(),
                      prior_healthy_translation_cm=pt*100, prior_healthy_rotation_deg=pr.rad2deg(),
                      forgetting_cm=100*forget)
        return dict(metrics={k: None if v is None else v.item() for k,v in metric.items()},
                    range_errors_cm=[float(e) if valid else None for e,valid in
                                     zip((err*100).tolist(), hits.tolist())],
                    weak_eigenvalues=eig.tolist(), healthy_eigenvalues=heig.tolist())


def pose_error(estimate, truth):
    return ((estimate[:3, 3]-truth[:3, 3]).norm(),
            so3_log(estimate[:3, :3] @ truth[:3, :3].T).norm())


def objective(model, ep, beta=.35, gamma=.5, lambda_d=1.):
    fork = model.prepare(ep)
    after = model.commit(fork, ep, 'multimodal_ttt_3step')
    g, p, d = model.score(fork, after, ep)
    g0, p0, _ = model.score(fork, fork.base, ep)
    loss = g+p+beta*(g0+p0)+gamma*(F.relu(g-g0.detach())+F.relu(p-p0.detach()))+lambda_d*d
    return loss, dict(geometry=g, pose=p, zero_geometry=g0, zero_pose=p0, forgetting=d)
