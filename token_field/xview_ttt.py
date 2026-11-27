"""Differentiable cross-view factors on a sparse Wendland chart.

All poses map source/chart coordinates into target camera coordinates.
Pose increments are translation-first left twists in the target frame.
"""
from dataclasses import dataclass
import math

import torch

from .field import accumulate
from .fusion import motion_jacobian
from .se3 import hat, se3_exp, se3_inv, se3_log, transform_points
from .ttt import linearize


def B_S(R, R_IS, t_IS):
    eye = torch.eye(3, device=R.device, dtype=R.dtype)
    return torch.cat((torch.cat((eye, -R @ hat(t_IS)), 1),
                      torch.cat((torch.zeros_like(R), R_IS.T), 1)))


def B_left(R, p):
    eye = torch.eye(3, device=R.device, dtype=R.dtype)
    return torch.cat((torch.cat((eye, hat(p) @ R), 1), torch.cat((torch.zeros_like(R), R), 1)))


def G_i(a):
    W = hat(a)
    t = a.norm()
    eye = torch.eye(3, device=a.device, dtype=a.dtype)
    # Stable right Jacobian even for zero iterate displacement.
    b = .5*torch.sinc(t/(2*math.pi)).square()
    c = torch.where(t < .01, 1/6-t.square()/120+t.pow(4)/5040,
                    (1-torch.sinc(t/math.pi))/t.square().clamp_min(1e-20))
    return torch.block_diag(eye, eye-b*W+c*W@W)


def adjoint(T):
    R = T[:3, :3]
    return torch.cat((torch.cat((R, hat(T[:3, 3])@R), 1), torch.cat((torch.zeros_like(R), R), 1)))


def project(x, K):
    z = x[..., 2:].clamp_min(1e-8)
    uv = (x @ K.T)[..., :2] / z
    return uv, (K[:2]-uv[..., None]*K[2])/z[..., None]


def sample(image, uv, stride=1):
    """Bilinear HWC samples, validity and exact derivative in original pixels."""
    xy = (uv-(stride-1)/2)/stride
    h, w, _ = image.shape
    valid = ((xy >= 0) & (xy < xy.new_tensor([w-1, h-1]))).all(-1)
    xy = xy.clamp_min(0).minimum(xy.new_tensor([w-1, h-1]))
    ij = xy.floor().long()
    i, j = ij[..., 0].clamp_max(w-2), ij[..., 1].clamp_max(h-2)
    u, v = (xy-torch.stack([i, j], -1)).unbind(-1)
    u, v = u[..., None], v[..., None]
    a, b, c, d = image[j, i], image[j, i+1], image[j+1, i], image[j+1, i+1]
    dx = (1-v)*(b-a)+v*(d-c)
    dy = (1-u)*(c-a)+u*(d-b)
    return (1-v)*a+v*c+u*dx, torch.stack([dx, dy], -1)/stride, valid


def normalize(value, jac=None, zncc=False):
    """Zero-mean unit population variance (ZNCC) or unit L2 norm (features)."""
    if zncc:
        value = value-value.mean(-1, keepdim=True)
        if jac is not None:
            jac = jac-jac.mean(-2, keepdim=True)
    norm = value.norm(dim=-1, keepdim=True)
    denom = norm.clamp_min(1e-12)
    unit = value/denom
    scale = math.sqrt(value.shape[-1]) if zncc else 1.
    if jac is not None:
        jac = (jac-(norm >= 1e-12)[..., None]*unit[..., None]*(unit[..., None]*jac).sum(-2, keepdim=True))*scale/denom[..., None]
    return unit*scale, jac


def huber(q):
    return torch.where(q < 1, .5*q.square(), q-.5)


@dataclass
class FactoredGroup:
    row: torch.Tensor
    cell: torch.Tensor
    psi: torch.Tensor
    a: torch.Tensor
    b: torch.Tensor

    @classmethod
    def contract(cls, basis, v, residual, sigma, confidence):
        norm = residual.norm(dim=-1)/sigma
        w = confidence / (sigma**2 * norm.clamp_min(1))
        return cls(basis.query, basis.cell, basis.psi, w*v.square().sum(-1), w*(v*residual).sum(-1))

    def blocks(self, touched):
        ix = torch.searchsorted(touched, self.cell)
        g = accumulate(self.b[self.row, None]*self.psi, ix, len(touched))
        H = self.psi.new_zeros(len(touched), self.psi.shape[-1], self.psi.shape[-1])
        for idx, p, a in zip(ix.split(512), self.psi.split(512), self.a[self.row].split(512)):
            H.index_add_(0, idx, (a[:, None]*p)[:, :, None]*p[:, None, :])
        return g, H

    def curvature(self, touched, dz):
        q = (self.psi*dz[torch.searchsorted(touched, self.cell)]).sum(-1)
        return (self.a*accumulate(q, self.row, len(self.a)).square()).sum()


@dataclass
class View:
    gray: torch.Tensor  # H,W,1 in [0,1]
    dino: torch.Tensor | None = None


class Warp:
    """One shared depth per source ray; optional fixed source tangent plane."""
    def __init__(self, xyz, K, source, normal=None):
        self.K = K
        self.uv, _ = project(xyz, K)
        self.direction = torch.nn.functional.normalize(xyz, dim=-1)
        offsets = torch.arange(-3, 4, device=xyz.device, dtype=xyz.dtype)
        self.grid = self.uv[:, None]+torch.cartesian_prod(offsets, offsets)
        invK = torch.linalg.inv(K)
        def plane_rays(grid):
            rays = torch.cat((grid, torch.ones_like(grid[..., :1])), -1) @ invK.T
            if normal is None:
                return rays*self.direction[:, None, 2:]
            dot = (rays*normal[:, None]).sum(-1, keepdim=True)
            safe = torch.where(dot.abs() > 1e-5, dot, 1e-5)
            return rays*((self.direction*normal).sum(-1)[:, None, None]/safe)
        self.bundle = plane_rays(self.grid)
        self.dino_bundle = self.direction[:, None]
        val, _, valid = sample(source.gray, self.grid)
        self.std = val[..., 0].std(dim=-1, unbiased=False)
        self.ok = valid.all(-1) & (xyz[:, 2] > .5) & (self.std >= 5/255)
        self.source = {'zncc': normalize(val[..., 0], zncc=True)[0]}
        if source.dino is not None:
            grid = self.uv[:, None]
            if normal is not None:
                # Revisit localization also warps a patch-stride descriptor
                # footprint on the measured surface. Pool before normalization.
                grid = grid+xyz.new_tensor([[0,0],[-14,0],[14,0],[0,-14],[0,14]])
                self.dino_bundle = plane_rays(grid)
            val, _, ok = sample(source.dino, grid, 14)
            self.source['dino'] = normalize(val.mean(1))[0]
            self.ok &= ok.all(1)

    def subset(self, ix):
        obj = object.__new__(Warp)
        obj.K = self.K
        for key in ('uv', 'direction', 'grid', 'bundle', 'dino_bundle', 'std', 'ok'):
            setattr(obj, key, getattr(self, key)[ix])
        obj.source = {k:v[ix] for k, v in self.source.items()}
        return obj

    def target(self, ranges, T, view, mode, derivative='depth', shift=None):
        fine = mode == 'zncc'
        rays = self.bundle if fine else self.dino_bundle
        ray_b = rays @ T[:3, :3].T
        x = ranges[:, None, None]*ray_b+T[:3, 3]
        uv, pi = project(x, self.K)
        if shift is not None:
            uv = uv+shift[:, None]
        val, spatial, ok = sample(view.gray if fine else view.dino, uv, 1 if fine else 14)
        valid = self.ok & ((x[..., 2] > .5) & ok).all(1)
        jac = None
        if derivative:
            if derivative == 'pose':
                dx = motion_jacobian(x.reshape(-1, 3)).reshape(*x.shape[:-1], 3, 6)
            elif derivative == 'depth':
                dx = ray_b[..., None]
            else:
                raise ValueError(derivative)
            jac = spatial @ (pi @ dx)
            jac = jac.flatten(1, 2) if fine else jac.mean(1)
        values = val.flatten(1) if fine else val.mean(1)
        value, jac = normalize(values, jac, fine)
        return value-self.source[mode], jac, valid


def visible_points(x, T, K, target_xyz=None, cell_px=5):
    """Conservative sparse z-buffer in the target view, from observed points only."""
    y = transform_points(T, x)
    uv, _ = project(y, K)
    w, h = [int(round(2*float(c)+1)) for c in K[:2, 2]]
    def bins(u):
        ij = (u/cell_px).floor().long()
        return ij[:, 0].clamp(0, w//cell_px)+(w//cell_px+1)*ij[:, 1].clamp(0, h//cell_px)
    pool = y if target_xyz is None else torch.cat((y, target_xyz))
    pixels, _ = project(pool, K)
    keep = (pool[:, 2] > .5) & ((pixels >= 0) & (pixels < K.new_tensor([w, h]))).all(-1)
    front = y.new_full(((w//cell_px+1)*(h//cell_px+1),), float('inf'))
    front.scatter_reduce_(0, bins(pixels[keep]), pool[keep, 2], reduce='amin')
    return ((y[:, 2] > .5) & ((uv >= 0) & (uv < K.new_tensor([w, h]))).all(-1)
            & (y[:, 2] < front[bins(uv)]+.18))


def polish_relative_pose(xyz, source, target, K, initial, P_rel, *, normals=None, target_xyz=None, iterations=5, rotation_landmarks=True):
    """Robust whole-frame GN; P_rel is in the target-camera left tangent."""
    if not 3 <= iterations <= 5:
        raise ValueError('expected 3–5 pose iterations')
    xyz_keep = visible_points(xyz, torch.eye(4, device=K.device, dtype=K.dtype), K)
    scene = xyz
    if rotation_landmarks:
        # The distant regime has less translational parallax. Use it when a
        # textured cohort exists, and retain the full cloud for visibility.
        distant = xyz_keep & (xyz.norm(dim=-1) >= 12)
        cohort = Warp(xyz[distant], K, source)
        enough = cohort.ok & visible_points(xyz, initial, K, target_xyz)[distant]
        if enough.sum() >= 24:
            xyz_keep = distant
    xyz = xyz[xyz_keep]
    normals = None if normals is None else normals[xyz_keep]
    ranges = xyz.norm(dim=-1)
    T = initial
    precision = torch.linalg.inv(P_rel)
    eye = torch.eye(6, dtype=K.dtype, device=K.device)
    modes = (['dino']*2 if source.dino is not None else [])
    modes += ['zncc']*(iterations-len(modes))
    history = []
    for level, mode in enumerate(modes):
        scale = (4, 2, 2, 1, 1)[level] if mode == 'zncc' else 1
        stage_source, stage_target, intr = source, target, K
        if scale > 1:
            intr = K.clone()
            intr[:2] /= scale
            intr[:2, 2] += .5/scale-.5
            def pyramid(view):
                gray = torch.nn.functional.avg_pool2d(view.gray.permute(2, 0, 1), scale)
                return View(gray.permute(1, 2, 0))
            stage_source, stage_target = pyramid(source), pyramid(target)
        warp = Warp(xyz, intr, stage_source, normals)
        r, J, valid = warp.target(ranges, T, stage_target, mode, 'pose')
        valid &= visible_points(scene, T, K, target_xyz)[xyz_keep]
        if valid.sum() < 6:
            history.append(dict(mode=mode, points=int(valid.sum()), accepted=False))
            continue
        r, J = r[valid], J[valid]
        # Residuals are vector-whitened; the same Huber loss is used in the guard.
        sigma = 2.1 if mode == 'zncc' else .35
        w = (r.norm(dim=-1)/sigma).clamp_min(1).reciprocal()/sigma**2
        A = (J*w[:, None, None]).flatten(0, 1).T
        prior = se3_log(T@se3_inv(initial))
        # Left differential of log(Exp(delta) T initial^-1) at delta=0.
        with torch.inference_mode(False), torch.enable_grad():
            rel = (T@se3_inv(initial)).detach().clone()
            origin = rel.new_zeros(6, requires_grad=True)
            L = torch.autograd.functional.jacobian(lambda d: se3_log(se3_exp(d)@rel), origin)
        H = A@J.flatten(0, 1)+L.T@precision@L
        g = A@r.flatten()+L.T@precision@prior
        delta = torch.linalg.solve(H+1e-5*eye, -g)
        before = huber(r.norm(dim=-1)/sigma).sum()+.5*prior@precision@prior
        active = warp.subset(valid)
        accepted = False
        for i in range(8):
            candidate = se3_exp(delta*(.5**i))@T
            rr, _, ok = active.target(ranges[valid], candidate, stage_target, mode, None)
            p = se3_log(candidate@se3_inv(initial))
            # Fixed sample count; leaving image support cannot lower the score.
            loss = torch.where(ok, huber(rr.norm(dim=-1)/sigma), huber(r.norm(dim=-1)/sigma)+1).sum()
            if loss+.5*p@precision@p < before:
                T = candidate
                accepted = True
                break
        history.append(dict(mode=mode, points=len(r), accepted=accepted))
    return T, history


def geometry_factors(decoder, chart, evidence):
    if any(getattr(evidence, name) is not None for name in
           ('free', 'replay', 'photo', 'descriptor', 'reprojection')):
        raise ValueError('coupled geometry accepts hits, signed band and Eikonal observations')
    factors = []
    loss = chart.tokens.new_zeros(())
    names = ['hits', 'band', 'eikonal']
    for name, group in zip([n for n in names if getattr(evidence, n) is not None],
                           linearize(decoder, chart, evidence)):
        r = group.residual[:, 0]
        robust = name != 'eikonal'
        loss = loss + ((huber(r.abs())*r.abs().clamp_min(1) if robust else .5*r.square())*group.weight).sum()
        factors.append(FactoredGroup(group.row, group.cell, group.jac[:, 0],
                                     group.weight, group.weight*r))
    return factors, loss


def coupled_step(decoder, chart, evidence, visual, damping=.001):
    """visual(state) retraces frozen ray identities. A lost gate invalidates a trial."""
    geo, loss = geometry_factors(decoder, chart, evidence)
    vis, cost, valid = visual(chart)
    groups = geo+vis
    touched = torch.cat([g.cell for g in groups]).unique(sorted=True)
    before = loss+cost
    if not len(touched) or not valid:
        return chart, (float(before.detach()), float(before.detach()))
    blocks = [g.blocks(touched) for g in groups]
    grad = sum(v[0] for v in blocks)
    eye = torch.eye(64, device=grad.device, dtype=grad.dtype)
    H = sum(v[1] for v in blocks)+damping*eye
    dz = torch.linalg.solve(H, -grad.unsqueeze(-1)).squeeze(-1)
    curvature = sum(g.curvature(touched, dz) for g in groups)+damping*dz.square().sum()
    alpha = (-(grad*dz).sum()/curvature.clamp_min(1e-20)).clamp(0, 1)
    for i in range(8):
        candidate = chart.with_state(tokens=chart.tokens.index_add(0, touched, dz*(alpha*.5**i)))
        _, gcost = geometry_factors(decoder, candidate, evidence)
        _, vcost, ok = visual(candidate)
        after = gcost+vcost
        if ok and torch.isfinite(after) and after <= before:
            return candidate, (float(before.detach()), float(after.detach()))
    return chart, (float(before.detach()), float(before.detach()))


class RayProfile:
    """Fixed rays, chart lattice and 5 cm bracket samples. Cache occupied COO edges.

    The bracket scan specializes the decoder to its affine MLS initialization
    (zero nonlinear basis). Final roots retain their implicit token derivative.
    """
    def __init__(self, chart, origins, directions, far=30., near=.7):
        self.o, self.d = origins, directions
        far = torch.as_tensor(far, dtype=origins.dtype, device=origins.device).expand(len(origins))
        steps = max(2, math.ceil((float(far.detach().max())-near)/.05)+1) if len(far) else 2
        self.ts = near+(far-near)[:, None]*torch.linspace(0, 1, steps, device=origins.device, dtype=origins.dtype)
        pts = origins[:, None]+self.ts[..., None]*directions[:, None]
        self.rows, self.cells, self.phi = [], [], []
        for start in range(0, pts.numel()//3, 2048):
            p = pts.reshape(-1, 3)[start:start+2048]
            row, cell, phi = self.basis(chart, p)
            self.rows.append(row+start)
            self.cells.append(cell)
            self.phi.append(phi)
        for name in ('rows', 'cells', 'phi'):
            v = getattr(self, name)
            if v:
                setattr(self, name, torch.cat(v))

    @staticmethod
    def basis(chart, y):
        row, cell = chart.neighbors(y)
        u = (y[row]-chart.centers[cell])/chart.spacing
        t = .5*u.norm(dim=-1)
        k = (1-t).clamp_min(0).pow(4)*(4*t+1)
        mass = accumulate(k, row, len(y))[row]
        good = mass >= 1e-12
        row, cell, u = row[good], cell[good], u[good]
        w = chart.spacing*k[good]/mass[good]
        return row, cell, w[:, None]*torch.cat([torch.ones_like(u[:, :1]), u], -1)

    def trace(self, chart, decoder):
        if not len(self.o):
            return self.o[:, 0], self.o[:, 0].bool()
        if torch.count_nonzero(decoder.basis_out.weight) or torch.count_nonzero(decoder.basis_out.bias):
            return decoder.ray_first_hit(chart, self.o, self.d, self.ts[:, 0], self.ts[:, -1],
                                         steps=self.ts.shape[1])
        with torch.no_grad():
            coeff = chart.tokens @ decoder.U[:4].T
            f = accumulate((self.phi*coeff[self.cells]).sum(-1), self.rows, self.ts.numel()).view_as(self.ts)
            supported = torch.zeros_like(f, dtype=torch.bool)
            supported.view(-1)[self.rows] = True
            crossing = supported[:, 1:] & supported[:, :-1] & (f[:, 1:]*f[:, :-1] <= 0)
            ray, j = crossing.nonzero(as_tuple=True)
            lo, hi = self.ts[ray, j], self.ts[ray, j+1]
            fl = f[ray, j]
            eligible = torch.ones_like(fl, dtype=torch.bool)
            for _ in range(22):
                if not len(ray):
                    break
                mid = (lo+hi)*.5
                row, cell, phi = self.basis(chart, self.o[ray]+mid[:, None]*self.d[ray])
                fm = accumulate((phi*coeff[cell]).sum(-1), row, len(mid))
                valid = torch.zeros_like(eligible)
                valid[row] = True
                eligible &= valid
                same = fl.sign()*fm.sign() > 0
                lo, hi = torch.where(same, mid, lo), torch.where(same, hi, mid)
            mid = (lo+hi)*.5
            p = self.o[ray]+mid[:, None]*self.d[ray]
            out = decoder(chart, p)
            slope = (out.gradient*self.d[ray]).sum(-1)
            tol = (1e-7+32*torch.finfo(mid.dtype).eps*(1+mid.abs()))*(1+slope.abs())
            eligible &= out.valid_mask & (out.sdf.abs() < tol) & (slope.abs() > 1e-8)
            first = mid.new_full((len(self.o),), float('inf'))
            first.scatter_reduce_(0, ray[eligible], mid[eligible], reduce='amin')
            hit = first.isfinite()
            t = torch.where(hit, first, 0.)
        if torch.is_grad_enabled():
            out = decoder(chart, self.o+t[:, None]*self.d)
            slope = (out.gradient*self.d).sum(-1).detach()
            t = t-(out.sdf-out.sdf.detach())/torch.where(hit, slope, 1.)*hit
        return t, hit


@torch.no_grad()
def target_visible(chart, decoder, y, n, T):
    """Reject an earlier supported SDF crossing between target camera and surface."""
    origin = se3_inv(T)[:3, 3].expand_as(y)
    line = y-origin
    distance = line.norm(dim=-1)
    front = ((n*(-line)).sum(-1) > .1) & (transform_points(T, y)[:, 2] > .5)
    ids = front.nonzero().flatten()
    if len(ids):
        profile = RayProfile(chart, origin[ids], line[ids]/distance[ids, None], distance[ids], near=.05)
        t, hit = profile.trace(chart, decoder)
        front = front.index_copy(0, ids, ~hit | (t >= distance[ids]-.05))
    return front


def shuffle_offsets(uv, depth, texture):
    """Derange target centers within predicted range and source texture bins."""
    labels = torch.bucketize(depth, depth.new_tensor([5., 10., 20.]))*3
    labels += torch.bucketize(texture, texture.new_tensor([.05, .12]))
    perm = torch.arange(len(uv), device=uv.device)
    for label in labels.unique():
        ids = torch.where(labels == label)[0]
        perm[ids] = ids.roll(1)
    return uv[perm]-uv, perm != torch.arange(len(uv), device=uv.device)


class VisualEvidence:
    """A fixed set of correspondence IDs, target patch offsets and confidence weights."""
    def __init__(self, decoder, chart, directions, source, targets, K, alternate_targets=(),
                 T_source_chart=None):
        """Directions and camera origins live in the chart. Targets map chart to camera."""
        self.decoder = decoder
        chart_source = None if T_source_chart is None else se3_inv(T_source_chart)
        origins = (torch.zeros_like(directions) if chart_source is None else
                   chart_source[:3,3].expand_as(directions))
        configurations = [(T, T if chart_source is None else T@chart_source, view)
                          for T, view in (*targets, *alternate_targets)]
        self.targets = configurations[:len(targets)]
        broad = RayProfile(chart, origins, directions)
        t, hit = broad.trace(chart, decoder)
        y = origins+t[:, None]*directions
        surface = decoder(chart, y)
        valid = hit & ((surface.gradient*directions).sum(-1).abs() >= .15)
        warp = Warp(y if T_source_chart is None else transform_points(T_source_chart, y), K, source)
        valid &= warp.ok
        # Find a common cohort for raw/polished poses and the permuted controls.
        # Re-derange after dropping invalid donor/recipient pairs. The final
        # permutation is a bijection within each retained range/texture bin.
        uv_targets = []
        for T, relative, view in configurations:
            valid &= target_visible(chart, decoder, y, surface.normal, T)
            uv_targets.append(project(transform_points(T, y), K)[0])
            for delta in (-.3, 0., .3):
                for mode in warp.source:
                    valid &= warp.target(t+delta, relative, view, mode, None)[2]
        ids = torch.where(valid)[0]
        while True:
            cohort = warp.subset(ids)
            common = cohort.ok.clone()
            shifts = []
            for uv, (_, relative, view) in zip(uv_targets, configurations):
                shift, paired = shuffle_offsets(uv[ids], t[ids], cohort.std)
                common &= paired
                for delta in (-.3, 0., .3):
                    for mode in cohort.source:
                        common &= cohort.target(t[ids]+delta, relative, view, mode, None, shift)[2]
                shifts.append(shift)
            if common.all():
                break
            ids = ids[common]
        self.ray_ids = ids
        self.shifts = shifts[:len(targets)]
        self.warp = cohort
        self.initial = t[ids]
        self.profile = RayProfile(chart, origins[ids], directions[ids])
        basis = decoder.sdf_basis_rows(chart, y[ids])
        # support[:,1] = physical RMS plane scatter in metres from retained rings only.
        scatter = accumulate(basis.weight*chart.support[basis.cell, 1], basis.query, len(ids))
        count = accumulate(basis.weight*chart.support[basis.cell, 0], basis.query, len(ids))
        self.confidence = (.05+(scatter/.065).clamp(0, 1).square()+8/count.clamp_min(8))/max(1, len(ids))

    @staticmethod
    def sigma(mode):
        return 2.1 if mode == 'zncc' else .35

    def evaluate(self, chart, shuffled=False):
        t, hit = self.profile.trace(chart, self.decoder)
        y = self.profile.o+t[:, None]*self.profile.d
        surf = self.decoder(chart, y)
        slope = (surf.gradient*self.profile.d).sum(-1)
        ok = hit & (slope.abs() >= .15) & ((t-self.initial).abs() <= .30001)
        basis = self.decoder.sdf_basis_rows(chart, y)
        factors = []
        cost = y.new_zeros(())
        for (T, relative, view), shift in zip(self.targets, self.shifts):
            ok &= target_visible(chart, self.decoder, y, surf.normal, T)
            for mode in self.warp.source:
                r, J, available = self.warp.target(t, relative, view, mode, 'depth', shift if shuffled else None)
                ok &= available
                sigma = self.sigma(mode)
                v = -J[..., 0]/torch.where(slope.abs() >= .15, slope, 1.)[:, None]
                confidence = self.confidence/(len(self.targets)*len(self.warp.source))
                factors.append(FactoredGroup.contract(basis, v, r, sigma, confidence))
                cost = cost+(confidence*huber(r.norm(dim=-1)/sigma)).sum()
        return factors, cost, bool(ok.all())

    def mvs(self):
        offsets = torch.linspace(-.3, .3, 27, device=self.initial.device, dtype=self.initial.dtype)
        costs = []
        for d in offsets:
            cost = torch.zeros_like(self.initial)
            for _, relative, view in self.targets:
                for mode in self.warp.source:
                    r, _, ok = self.warp.target(self.initial+d, relative, view, mode, None)
                    c = huber(r.norm(dim=-1)/self.sigma(mode))
                    cost += torch.where(ok, c, float('inf'))
            cost /= len(self.targets)*len(self.warp.source)
            costs.append(cost+.5*(d/.30).square()/(self.confidence*max(1,len(cost))).clamp_min(.05))
        return self.initial+offsets[torch.stack(costs).argmin(0)]


    def fuse_mvs(self, chart, refined):
        """Explicit Wendland splat of metric offsets into the MLS plane intercepts.

        Each cell fits a constant displacement to incident MVS observations.
        Sparse scatter controls the precision of a zero-displacement prior.
        The original plane slopes, lattice and MLS blending rule stay fixed.
        """
        y = self.profile.o+refined[:, None]*self.profile.d
        b = self.decoder.sdf_basis_rows(chart, y)
        residual, _ = self.decoder.sdf(chart, y)
        weight = b.weight*self.confidence[b.query]*max(1, len(refined))
        mass = accumulate(weight, b.cell, len(chart.centers))
        total = accumulate(-weight*residual[b.query], b.cell, len(chart.centers))
        scatter = chart.support[:, 1].clamp_min(.005)
        stiffness = (.025/scatter).square()
        offset = total/(mass+stiffness)
        # The initialized MLS basis is [1, u_x, u_y, u_z], with U=[I | 0].
        tokens = torch.cat((chart.tokens[:, :1]+offset[:, None]/chart.spacing, chart.tokens[:, 1:]), 1)
        return chart.with_state(tokens=tokens)
