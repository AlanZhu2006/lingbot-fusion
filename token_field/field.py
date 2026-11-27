"""Metric token charts. All decoder query positions and directions are chart-local.

The sparse basis uses COO edges (query, cell). No query-by-map tensor is built.
Chart geometry consists exclusively of grid centers, spacing, and an SE(3) anchor.
"""
from dataclasses import dataclass
from copy import copy
import math
import torch
from torch import nn
from torch.nn import functional as F


class SubmapTokenField:
    """Sparse chart with a fixed metric lattice and replaceable anchor/token state.

    anchor maps local to world. centers are local voxel centers, tokens have
    width 64, and the two support channels are observation count and confidence.
    The caller chooses a floating dtype and device through the input tensors.
    """

    def __init__(self, anchor, centers, spacing, tokens, support):
        k = len(centers)
        if (centers.shape != (k, 3) or tokens.shape != (k, 64) or support.shape != (k, 2)
                or anchor.shape != (4, 4) or not math.isfinite(spacing) or spacing <= 0):
            raise ValueError("Invalid chart shapes or spacing")
        self.anchor, self.centers, self.spacing = anchor, centers, float(spacing)
        self.tokens, self.support = tokens, support
        # A grid may be centered at integer or half-integer multiples of h.
        self.origin = centers[0].detach() if k else centers.new_zeros(3)
        xyz = (centers - self.origin) / spacing
        grid = xyz.round().long()
        if not torch.all((xyz - grid).abs() < 0.002) or (grid.abs() >= 2**20 - 3).any():
            raise ValueError("Centers must lie on a common packable voxel lattice")
        self.keys, self.order = self._pack(grid).sort()
        if (self.keys[1:] == self.keys[:-1]).any():
            raise ValueError("Duplicate grid centers")
        axis = torch.arange(-1, 3, device=centers.device)
        self.offsets = torch.cartesian_prod(axis, axis, axis)

    @staticmethod
    def _pack(q):
        a, b, c = (q + 2**20).unbind(-1)
        return (a << 42) | (b << 21) | c

    def with_state(self, *, tokens=None, anchor=None):
        """Functional state update, sharing the immutable voxel index."""
        chart = copy(self)
        if tokens is not None:
            if tokens.shape != self.tokens.shape:
                raise ValueError("Token shape changed")
            chart.tokens = tokens
        if anchor is not None:
            chart.anchor = anchor
        return chart

    def to(self, *args, **kwargs):
        """Move chart tensors together using Tensor.to device/dtype arguments."""
        return type(self)(self.anchor.to(*args, **kwargs), self.centers.to(*args, **kwargs),
                          self.spacing, self.tokens.to(*args, **kwargs),
                          self.support.to(*args, **kwargs))

    def neighbors(self, y):
        """Every cell strictly inside the open 2h ball (boundary weight is zero)."""
        base = ((y.detach() - self.origin) / self.spacing).floor().long()
        candidates = base[:, None] + self.offsets
        keys = self._pack(candidates)
        if not len(self.keys):
            empty = keys.new_empty(0)
            return empty, empty
        ix = torch.searchsorted(self.keys, keys).clamp_max(len(self.keys) - 1)
        found = (self.keys[ix] == keys) & (candidates.abs() < 2**20).all(-1)
        row, col = found.nonzero(as_tuple=True)
        cell = self.order[ix[row, col]]
        inside = (y.detach()[row] - self.centers[cell]).square().sum(-1) < (2 * self.spacing)**2
        return row[inside], cell[inside]


def accumulate(src, row, n):
    return src.new_zeros((n, *src.shape[1:])).index_add(0, row, src)


@dataclass
class BasisRows:
    query: torch.Tensor
    cell: torch.Tensor
    psi: torch.Tensor  # E x 64
    valid_mask: torch.Tensor
    weight: torch.Tensor
    dpsi: torch.Tensor | None  # E x 3 x 64, chart metric derivatives


@dataclass
class FieldOutput:
    sdf: torch.Tensor
    gradient: torch.Tensor
    normal: torch.Tensor
    descriptor: torch.Tensor
    rgb: torch.Tensor
    valid_mask: torch.Tensor


class ImplicitTokenDecoder(nn.Module):

    def __init__(self, eps=1e-12):
        super().__init__()
        self.eps = eps
        self.hidden = nn.Linear(3, 32)
        self.basis_out = nn.Linear(32, 12)
        nn.init.zeros_(self.basis_out.weight)
        nn.init.zeros_(self.basis_out.bias)
        self.U = nn.Parameter(torch.empty(16, 64))
        nn.init.orthogonal_(self.U)
        self.descriptor_head = nn.Linear(64, 32)
        self.color_hidden = nn.Linear(67, 32)
        self.color_out = nn.Linear(32, 3)

    def sdf_basis_rows(self, submap, y, *, derivatives=False):
        """COO coefficients for F[y] and, optionally, dF[y]/dy at fixed Z."""
        h = submap.spacing
        row, cell = submap.neighbors(y)
        u = (y[row] - submap.centers[cell]) / h
        t = torch.linalg.vector_norm(u, dim=-1) * .5
        a = (1 - t).clamp_min(0)
        k = a**4 * (4 * t + 1)
        mass = accumulate(k, row, len(y))
        valid = mass >= self.eps
        denom = mass.clamp_min(self.eps)[row]
        w = k / denom * valid[row]
        pre = self.hidden(u)
        phi = torch.cat((torch.ones_like(u[:, :1]), u, self.basis_out(F.silu(pre))), -1)
        proj = phi @ self.U
        psi = (h * w[:, None]) * proj
        dpsi = None
        if derivatives:
            # dk/dy has no division by distance and is smooth at a cell center.
            dk = (-5 / h * a**3)[:, None] * u
            dw = (dk - w[:, None] * accumulate(dk, row, len(y))[row]) / denom[:, None]
            s = pre.sigmoid()
            ds = s * (1 + pre * (1 - s))
            nonlinear = (self.basis_out.weight.T @ self.U[4:])
            dproj = self.U[1:4] + (self.hidden.weight.T * ds[:, None, :]) @ nonlinear
            dpsi = (h * dw[:, :, None] * proj[:, None] +
                    w[:, None, None] * dproj) * valid[row, None, None]
        return BasisRows(row, cell, psi, valid, w, dpsi)

    def sdf(self, submap, y):
        b = self.sdf_basis_rows(submap, y)
        return accumulate((b.psi * submap.tokens[b.cell]).sum(-1), b.query, len(y)), b.valid_mask

    def descriptor(self, latent, *, derivatives=False):
        """Normalized descriptor and optional Jacobian with respect to pooled Z."""
        raw = self.descriptor_head(latent)
        norm = raw.norm(dim=-1, keepdim=True)
        denom = norm.clamp_min(self.eps)
        value = raw / denom
        if not derivatives:
            return value
        W = self.descriptor_head.weight
        radial = value[:, :, None] * (value @ W)[:, None]
        jac = (W - (norm >= self.eps)[:, :, None] * radial) / denom[:, :, None]
        return value, jac

    def radiance(self, latent, view, *, derivatives=False):
        """View-dependent RGB and optional Jacobian with respect to pooled Z."""
        pre = self.color_hidden(torch.cat((latent, F.normalize(view, dim=-1)), -1))
        rgb = self.color_out(F.silu(pre)).sigmoid()
        if not derivatives:
            return rgb
        s = pre.sigmoid()
        dsilu = s * (1 + pre * (1 - s))
        linear = (self.color_out.weight * dsilu[:, None]) @ self.color_hidden.weight[:, :64]
        return rgb, (rgb * (1 - rgb))[:, :, None] * linear

    def forward(self, submap, y, view=None):
        b = self.sdf_basis_rows(submap, y, derivatives=True)
        z = submap.tokens[b.cell]
        sdf = accumulate((b.psi * z).sum(-1), b.query, len(y))
        grad = accumulate((b.dpsi @ z[:, :, None]).squeeze(-1), b.query, len(y))
        # Machine epsilon preserves exact affine normals to FP64 precision.
        normal = grad / (grad.norm(dim=-1, keepdim=True) + torch.finfo(y.dtype).eps)
        latent = accumulate(b.weight[:, None] * z, b.query, len(y))
        desc = self.descriptor(latent)
        rgb = self.radiance(latent, torch.zeros_like(y) if view is None else view)
        return FieldOutput(sdf, grad, normal, desc * b.valid_mask[:, None],
                           rgb * b.valid_mask[:, None], b.valid_mask)

    def ray_first_hit(self, submap, origins, dirs, t_min, t_max, steps=64):
        """First supported, transversal crossing resolved by the sampling grid.

        Returns (distance parameter, hit mask), with zero for misses. Directions
        of unit length give metric range. Increase steps for thin support or
        multiple crossings within a sample interval. The discrete choice of hit
        is fixed in backward. Tangencies have no finite implicit derivative.
        """
        if steps < 2:
            raise ValueError("At least two bracket samples required")
        n = len(origins)

        def evaluate(p):
            chunks = [self.sdf(submap, q) for q in p.split(512)]
            return tuple(torch.cat(x) for x in zip(*chunks))

        with torch.no_grad():
            lo, hi = [
                torch.as_tensor(x, device=dirs.device, dtype=dirs.dtype).expand(n)
                for x in (t_min, t_max)
            ]
            if (hi <= lo).any():
                raise ValueError("Invalid ray interval")
            frac = torch.linspace(0, 1, steps, device=dirs.device, dtype=dirs.dtype)
            ts = lo[:, None] + (hi - lo)[:, None] * frac
            p = origins[:, None] + ts[:, :, None] * dirs[:, None]
            f, ok = evaluate(p.reshape(-1, 3))
            f, ok = f.reshape(n, steps), ok.reshape(n, steps)
            cross = (f[:, 1:].sign() * f[:, :-1].sign() <= 0) & ok[:, 1:] & ok[:, :-1]
            ray, j = cross.nonzero(as_tuple=True)
            left, right, fl = ts[ray, j], ts[ray, j + 1], f[ray, j]
            eligible = torch.ones_like(fl, dtype=torch.bool)
            for _ in range(48 if dirs.dtype == torch.float64 else 24):
                if not len(ray):
                    break
                mid = (left + right) * .5
                fm, supported = evaluate(origins[ray] + mid[:, None] * dirs[ray])
                eligible &= supported
                same = fl.sign() * fm.sign() > 0
                left = torch.where(same, mid, left)
                right = torch.where(same, right, mid)
            roots = (left + right) * .5
            # Reject a jump over an unsupported interval and singular roots.
            probe = self(submap, origins[ray] + roots[:, None] * dirs[ray])
            slope = (probe.gradient * dirs[ray]).sum(-1)
            tol = 64 * torch.finfo(dirs.dtype).eps * (1 + roots.abs()) * (1 + slope.abs())
            eligible &= probe.valid_mask & (probe.sdf.abs() <= tol) & (slope.abs() > self.eps)
            first = lo.new_full((n, ), float('inf')).scatter_reduce(0,
                                                                    ray[eligible],
                                                                    roots[eligible],
                                                                    reduce='amin')
            hit = first.isfinite()
            root = torch.where(hit, first, 0.)
        y = origins + root[:, None] * dirs
        out = self(submap, y)
        slope = (out.gradient * dirs).sum(-1).detach()
        correction = (out.sdf - out.sdf.detach()) / torch.where(hit, slope, 1.)
        return root - torch.where(hit, correction, 0.), hit
