"""Functional, unrolled block-Jacobi Gauss-Newton in touched token coordinates.

Each residual group is averaged over its valid observations. Huber IRLS uses
the exact Huber score and a positive semidefinite GN approximation. The block
diagonal discards cross-cell Hessian blocks only. A scalar quadratic line
minimization accounts for coupling when adding the simultaneous block steps.
"""
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .field import accumulate
from .fusion import project
from .se3 import transform_points


@dataclass
class Evidence:
    """All positions/directions are chart-local. Sigmas may be scalar or per hit.

    hits=(y,sigma), band=(y,n,signed_offset,sigma), free/eikonal=y,
    replay=(y,old_sdf,sigma), photo=(y,view,rgb), descriptor=(y,descriptor).
    reprojection=(origins,dirs,t_min,t_max,T_camera_chart,K,pixels) observes
    first-hit positions from a second camera. Independent groups have unit weight
    unless overridden in weights. Old evidence targets are caller-frozen data.
    """
    hits: tuple | None = None
    band: tuple | None = None
    free: torch.Tensor | None = None
    eikonal: torch.Tensor | None = None
    replay: tuple | None = None
    photo: tuple | None = None
    descriptor: tuple | None = None
    reprojection: tuple | None = None
    weights: dict | None = None


@dataclass
class Linearization:
    residual: torch.Tensor  # [N,C]
    jac: torch.Tensor  # [E,C,64]
    row: torch.Tensor
    cell: torch.Tensor
    weight: torch.Tensor  # IRLS weight per sample


def linearize(decoder, chart, data):
    groups = []

    def add(name, b, residual, jac, robust=False):
        mask = b.valid_mask
        scale = (data.weights or {}).get(name, 1.) / mask.sum().to(residual.dtype).clamp_min(1)
        weight = mask.to(residual.dtype) * scale
        if robust:
            weight = weight / residual[:, 0].abs().clamp_min(1.)
        groups.append(Linearization(residual, jac, b.query, b.cell, weight))

    def scalar(name, y, target, sigma, hinge=False, robust=False):
        b = decoder.sdf_basis_rows(chart, y)
        pred = accumulate((b.psi * chart.tokens[b.cell]).sum(-1), b.query, len(y))
        sigma = torch.as_tensor(sigma, device=y.device, dtype=y.dtype).expand_as(pred)
        if (sigma <= 0).any():
            raise ValueError("Observation sigmas must be positive")
        r = (pred - target) / sigma
        derivative = sigma.reciprocal()
        if hinge:
            derivative = derivative * (r < 0)
            r = r.clamp_max(0)
        add(name, b, r[:, None], (b.psi * derivative[b.query, None])[:, None], robust)

    if data.hits is not None:
        y, sigma = data.hits
        scalar("hits", y, 0., sigma, robust=True)
    if data.band is not None:
        y, n, t, sigma = data.band
        t = torch.as_tensor(t, device=y.device, dtype=y.dtype).expand(len(y))
        scalar("band", y + t[:, None] * n, t, sigma, robust=True)
    if data.free is not None:
        scalar("free", data.free, 0., 1., hinge=True)
    if data.replay is not None:
        scalar("replay", *data.replay)
    if data.eikonal is not None:
        y = data.eikonal
        b = decoder.sdf_basis_rows(chart, y, derivatives=True)
        g = accumulate((b.dpsi @ chart.tokens[b.cell, :, None]).squeeze(-1), b.query, len(y))
        length = g.norm(dim=-1, keepdim=True)
        unit = g / torch.where(length > 0, length, 1.)
        J = unit[b.query, None] @ b.dpsi
        add("eikonal", b, length - 1, J)

    for name, obs in (("photo", data.photo), ("descriptor", data.descriptor)):
        if obs is None:
            continue
        y, target = obs[0], obs[-1]
        b = decoder.sdf_basis_rows(chart, y)
        latent = accumulate(b.weight[:, None] * chart.tokens[b.cell], b.query, len(y))
        if name == "photo":
            pred, J = decoder.radiance(latent, obs[1], derivatives=True)
        else:
            pred, J = decoder.descriptor(latent, derivatives=True)
        add(name, b, pred - target, b.weight[:, None, None] * J[b.query])

    if data.reprojection is not None:
        o, d, t0, t1, T, K, uv = data.reprojection
        t, hit = decoder.ray_first_hit(chart, o, d, t0, t1)
        y = o[hit] + d[hit] * t[hit, None]
        cam = transform_points(T, y)
        front = cam[:, 2] > 1e-6
        y, cam, d, uv = y[front], cam[front], d[hit][front], uv[hit][front]
        pix, A = project(cam, K)
        b = decoder.sdf_basis_rows(chart, y, derivatives=True)
        g = accumulate((b.dpsi @ chart.tokens[b.cell, :, None]).squeeze(-1), b.query, len(y))
        slope = (g * d).sum(-1)
        du_dt = (A @ T[:3, :3] @ d[:, :, None]).squeeze(-1)
        J = -(du_dt / slope[:, None])[b.query, :, None] * b.psi[:, None]
        add("reprojection", b, pix - uv, J)
    return groups


class TokenTTTUpdater(nn.Module):

    def __init__(self, eta=.8, damping=.001):
        super().__init__()
        if not (0 < eta < 1 and damping > 0):
            raise ValueError("Expected 0 < eta < 1 and positive damping")
        self.logit_eta = nn.Parameter(torch.tensor(float(eta)).logit())
        self.raw_damping = nn.Parameter(torch.tensor(float(damping)).expm1().log())

    def forward(self, decoder, submap, data, touched, steps=1):
        """Return a new chart. The frozen complement has no backward path,
        even if read by a coupled residual or an outer query. No weight mutation.
        """
        if steps not in (0, 1, 2, 3):
            raise ValueError("TTT supports zero through three steps")
        touched = touched.unique(sorted=True)
        z0 = submap.tokens.index_select(0, touched)
        frozen = submap.tokens.detach()
        z = z0

        def state():
            return submap.with_state(tokens=frozen.index_copy(0, touched, z))

        if not len(touched):
            return state()
        lam = F.softplus(self.raw_damping)
        eye = torch.eye(64, device=z.device, dtype=z.dtype)
        for _ in range(steps):
            grad = lam * (z - z0)
            H = (lam * eye).expand(len(z), 64, 64)
            active = []
            for group in linearize(decoder, state(), data):
                ix = torch.searchsorted(touched, group.cell).clamp_max(len(z) - 1)
                keep = touched[ix] == group.cell
                cell, row, J = ix[keep], group.row[keep], group.jac[keep]
                weighted = J * group.weight[row, None, None]
                grad = grad.index_add(0, cell,
                                      (weighted.mT @ group.residual[row, :, None]).squeeze(-1))
                # Stream edge products so inference also fits large scan batches.
                for start in range(0, len(cell), 256):
                    s = slice(start, start + 256)
                    H = H.index_add(0, cell[s], weighted[s].mT @ J[s])
                active.append((group, row, cell, J))
            direction = torch.linalg.solve(H, -grad[:, :, None]).squeeze(-1)
            curvature = lam * direction.square().sum()
            for group, row, cell, J in active:
                Jd = accumulate((J @ direction[cell, :, None]).squeeze(-1), row,
                                len(group.residual))
                curvature = curvature + (group.weight[:, None] * Jd.square()).sum()
            nonzero = curvature > torch.finfo(z.dtype).tiny
            ratio = -(grad * direction).sum() / torch.where(nonzero, curvature, 1.)
            step = torch.where(nonzero, ratio.clamp(0, 1), 1.)
            z = z + self.logit_eta.sigmoid() * step * direction
        return state()
