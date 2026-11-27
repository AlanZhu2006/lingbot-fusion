"""Run the deterministic mathematical, physical and held-out Phase 0 checks."""
import os

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import sys

sys.dont_write_bytecode = True

# A CUDA-enabled PyTorch build can enumerate devices internally when starting
# its autograd engine, even for a CPU-only graph with CUDA_VISIBLE_DEVICES=''.
# On the local workstation give the verifier a private CPU-only /dev first.
if __name__ == '__main__' and os.path.exists('/dev/nvidiactl'):
    import shutil
    bwrap = shutil.which('bwrap')
    if bwrap:
        os.execv(bwrap, [
            bwrap, '--bind', '/', '/', '--dev', '/dev', '--', sys.executable, '-u',
            os.path.abspath(__file__), *sys.argv[1:]
        ])

import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch.nn import functional as F
from token_field import (ImplicitTokenDecoder, SubmapTokenField, MetricGCA, Evidence,
                         TokenTTTUpdater, DifferentiablePoseSolver, extract_weak_subspace,
                         TokenPGGO, build_mode_mask)
from token_field.field import accumulate
from token_field.fusion import motion_jacobian, project
from token_field.ttt import linearize
from token_field.pggo import seam
from token_field.se3 import (se3_exp, se3_log, se3_inv, transform_points, se3_damped_relative,
                             se3_damped_update)
from token_field.oq01 import benchmark

D = torch.float64


def seed(value):
    # Seed the CPU generator directly.
    torch.random.default_generator.manual_seed(value)


def array(x, dtype=D):
    return torch.tensor(x, dtype=dtype)


def plane(dec, centers=None, normals=None, offsets=None):
    """Construct exact affine local coefficients via the right inverse of U."""
    dtype = dec.U.dtype
    if centers is None:
        axis = torch.arange(-2, 3, dtype=dtype)
        centers = torch.cartesian_prod(axis, axis, axis) * .1
    if normals is None:
        normals = F.normalize(array([[.28, -.41, .87]], dtype), dim=-1).expand_as(centers)
    if offsets is None:
        offsets = centers.new_full((len(centers), ), .012)
    coeff = centers.new_zeros(len(centers), 16)
    coeff[:, 0] = ((centers * normals).sum(-1) - offsets) / .1
    coeff[:, 1:4] = normals
    with torch.no_grad():
        tokens = coeff @ torch.linalg.pinv(dec.U).T
    return SubmapTokenField(torch.eye(4, dtype=dtype), centers, .1, tokens,
                            centers.new_ones(len(centers), 2)), normals[0]


def test_plane():
    records = {}
    for dtype, tol in ((D, 1e-12), (torch.float32, 1e-5)):
        dec = ImplicitTokenDecoder().to(dtype)
        chart, n = plane(dec)
        y = torch.rand(67, 3, dtype=dtype) * .29 - .145
        y[0] = chart.centers[62]
        out = dec(chart, y)
        truth = y @ n - .012
        b = dec.sdf_basis_rows(chart, y)
        measured = torch.zeros(len(y), len(chart.centers), dtype=torch.bool)
        measured[b.query, b.cell] = True
        dist = (y[:, None] - chart.centers).square().sum(-1)
        assert torch.equal(measured, dist < (.2**2))
        reconstruction = accumulate((b.psi * chart.tokens[b.cell]).sum(-1), b.query, len(y))
        assert out.valid_mask.all() and torch.equal(out.sdf, reconstruction)
        errors = dict(sdf=(out.sdf - truth).abs().max().item(),
                      gradient=(out.gradient - n).abs().max().item(),
                      normal=(out.normal - n).abs().max().item())
        assert max(errors.values()) < tol, errors
        # Exercise learned nonlinear features AND nonuniform neighboring tokens.
        with torch.no_grad():
            dec.basis_out.weight.normal_(std=.03)
        noisy = chart.with_state(tokens=chart.tokens + torch.randn_like(chart.tokens) * .12)
        y = y.requires_grad_()
        out = dec(noisy, y)
        autodiff = torch.autograd.grad(out.sdf.sum(), y)[0]
        errors["nonlinear_gradient"] = (out.gradient - autodiff).abs().max().item()
        assert errors["nonlinear_gradient"] < tol
        records[str(dtype)] = errors
    return records


def test_transport():
    result = {}
    for dtype, tol in ((D, 1e-12), (torch.float32, 1e-5)):
        dec = ImplicitTokenDecoder().to(dtype)
        chart, _ = plane(dec)
        a, b = se3_exp(array([[.4, -.2, .6, .5, .4, -.3], [-.7, .3, .8, -.1, .25, .9]], dtype))
        y = torch.rand(41, 3, dtype=dtype) * .2 - .1
        world = transform_points(a, y)
        old = dec(chart.with_state(anchor=a), transform_points(se3_inv(a), world))
        moved = chart.with_state(anchor=b @ a)
        new = dec(moved, transform_points(se3_inv(moved.anchor), transform_points(b, world)))
        normal0 = old.normal @ a[:3, :3].T @ b[:3, :3].T
        normal1 = new.normal @ moved.anchor[:3, :3].T
        vals = dict(sdf=(old.sdf - new.sdf).abs().max().item(),
                    normal=(normal0 - normal1).abs().max().item(),
                    descriptor=(old.descriptor - new.descriptor).abs().max().item())
        assert new.valid_mask.all() and max(vals.values()) < tol, vals
        xi = array([[0, 0, 0, 0, 0, 0], [.3, .2, -.7, 1e-7, 0, 0], [.4, -.2, .3, 0, 3.1415926, 0]],
                   dtype)
        g = se3_exp(xi)
        assert (se3_exp(se3_log(g)) - g).abs().max() < tol
        for damping in (se3_damped_update, se3_damped_relative):
            assert torch.allclose(damping(a, b, 0), a, atol=tol)
            assert torch.allclose(damping(a, b, 1), b, atol=tol)
        result[str(dtype)] = vals
    return result


def test_locality():
    dec = ImplicitTokenDecoder().double()
    centers = torch.cartesian_prod(torch.arange(3), torch.arange(3), torch.arange(1)).double() * .1
    chart, n = plane(dec, torch.cat((centers, centers + array([1, 0, 0]))))
    z = chart.tokens.requires_grad_()
    y = array([[.024, .054, .018], [.076, .125, .041]])
    touched = chart.neighbors(y)[1].unique()
    mask = torch.ones(len(z), dtype=torch.bool)
    mask[touched] = False
    remote = chart.centers[mask] + .011
    base = dec(chart, remote)
    tt = TokenTTTUpdater().double()
    data = Evidence(hits=(y, .02), free=y, eikonal=y, replay=(y, array([.021, .015]), .08))
    after = tt(dec, chart, data, touched, steps=3)
    out = dec(after, remote)
    grad = torch.autograd.grad(after.tokens.sum() + out.sdf.sum(), z)[0]
    errors = dict(tokens=(after.tokens[mask] - z[mask]).abs().max().item(),
                  sdf=(out.sdf - base.sdf).abs().max().item(),
                  normals=(out.normal - base.normal).abs().max().item(),
                  descriptors=(out.descriptor - base.descriptor).abs().max().item(),
                  untouched_gradient=grad[mask].abs().max().item())
    assert max(errors.values()) == 0.
    errors['touched_max_update'] = (after.tokens[touched] - z[touched]).abs().max().item()
    assert errors['touched_max_update'] > 0
    return errors


def test_ray():
    dec = ImplicitTokenDecoder().double()
    chart, n = plane(dec)
    z = chart.tokens.detach().requires_grad_()
    chart = chart.with_state(tokens=z)
    o = array([[.013, .018, -.3]])
    d = F.normalize(array([[.11, -.06, 1]]), dim=-1)

    def hit(tokens):
        t, mask = dec.ray_first_hit(chart.with_state(tokens=tokens), o, d, .01, .7)
        assert mask.item()
        return t[0]

    t = hit(z)
    analytic = torch.autograd.grad(t, z)[0]
    pos = torch.unravel_index(analytic.abs().argmax(), analytic.shape)
    v = torch.zeros_like(z)
    v[pos] = 1.
    with torch.no_grad():
        delta = 1e-5
        fd = (hit(z + delta * v) - hit(z - delta * v)) / (2 * delta)
    truth = (.012 - o @ n) / (d @ n)
    error = (analytic[pos] - fd).abs() / fd.abs()
    assert error < 1e-3 and (t - truth).abs() < 1e-12
    # Two disconnected charts along a ray: the nearest supported root wins.
    zs = array([[0., 0., .2], [0., 0., .8]])
    twin, _ = plane(dec, zs, array([[0., 0., 1.], [0., 0., 1.]]), array([.2, .8]))
    rays = array([[0., 0., 0.], [1., 0., 0.]])
    rt, ok = dec.ray_first_hit(twin, rays, array([[0., 0., 1.]]).expand_as(rays), .01, 1.)
    assert ok.tolist() == [True, False] and abs(rt[0] - .2) < 1e-12
    # Opposite signs on isolated support islands without a zero are a miss.
    twin, _ = plane(dec, zs, array([[0., 0., 1.], [0., 0., 1.]]), array([1., 0.]))
    _, ok = dec.ray_first_hit(twin, rays[:1], array([[0., 0., 1.]]), .2, .8, steps=2)
    assert not ok.any()
    # Independent directional differences for every observation Jacobian used
    # by TTT, including pixel reprojection through a root into a second camera.
    with torch.no_grad():
        noisy = chart.with_state(tokens=z + .02 * torch.randn_like(z))
        V = torch.randn_like(z)
        T = se3_exp(array([.18, 0, 1., 0, 0, 0]))
        K = array([[120., 0, 80], [0, 120., 60], [0, 0, 1.]])
        y = array([[.02, .03, -.015], [.01, -.04, .061]])
        view = n.expand_as(y)
        evidence = Evidence(hits=(y, .12),
                            band=(y, view, .027, .03),
                            free=y,
                            eikonal=y,
                            replay=(y, 0., .1),
                            photo=(y, view, y.sigmoid()),
                            descriptor=(y, noisy.tokens[:2, :32]),
                            reprojection=(o, d, .01, .7, T, K, array([[70., 83.]])))
        groups = linearize(dec, noisy, evidence)
        sides = [
            linearize(dec, noisy.with_state(tokens=noisy.tokens + sign * delta * V), evidence)
            for sign in (1, -1)
        ]
        jacobian_errors = {}
        for name, g, plus, minus in zip(
            ('hits', 'band', 'free', 'replay', 'eikonal', 'photo', 'descriptor', 'reprojection'),
                groups, *sides):
            pred = accumulate((g.jac @ V[g.cell, :, None]).squeeze(-1), g.row, len(g.residual))
            fd_group = (plus.residual - minus.residual) / (2 * delta)
            err = (pred - fd_group).abs().max().item()
            assert err < 1e-6, (name, err)
            jacobian_errors[name] = err
    return dict(t=t.item(),
                analytic=analytic[pos].item(),
                finite_difference=fd.item(),
                relative_error=error.item(),
                cell=int(pos[0]),
                channel=int(pos[1]),
                ttt_jacobian_errors=jacobian_errors)


def test_meta():
    seed(501)
    dec = ImplicitTokenDecoder().double()
    encoder = MetricGCA().double()
    updater = TokenTTTUpdater(eta=.65, damping=.03).double()
    solver = DifferentiablePoseSolver(iterations=2, damping=.002)
    axis = torch.arange(-1, 2, dtype=D)
    centers = torch.cartesian_prod(axis, axis, array([0.])) * .1
    chart, n = plane(dec, centers)
    k = len(centers)
    cells = torch.arange(k).repeat(2)
    imu = torch.randn(k, 12, dtype=D) * .1
    rgb = (torch.randn(len(cells), 2048, dtype=D), cells)
    lidar = (torch.randn(len(cells), 12, dtype=D), cells)

    # A commits an affine chart. B sees independent noisy surface hits and
    # multimodal features. Only C supplies the outer pose and geometry labels.
    def samples(count):
        xy = torch.rand(count, 2, dtype=D) * .16 - .08
        return torch.cat((xy, ((.012 - xy @ n[:2]) / n[2])[:, None]), -1)

    b = samples(16) + .001 * torch.randn(16, 3, dtype=D)
    c = samples(19)
    probe = samples(13) + .012 * n
    truth = se3_exp(array([.003, -.007, .018, .015, .009, -.011]))
    cloud = transform_points(se3_inv(truth), c)
    data = Evidence(hits=(b, .04),
                    band=(b, n.expand_as(b), .023, .04),
                    eikonal=b,
                    free=b + .03 * n,
                    replay=(centers, (centers @ n - .012).detach(), .1),
                    photo=(b, n.expand_as(b), b.new_full((len(b), 3), .4)),
                    descriptor=(b, dec(chart, b).descriptor.detach()),
                    weights={
                        'eikonal': .02,
                        'photo': .01,
                        'descriptor': .01
                    })
    params = list(dec.parameters()) + list(encoder.parameters()) + list(updater.parameters())
    opt = torch.optim.Adam(params, lr=1.2e-5)
    losses, poses, geoms, grads = [], [], [], {}
    for iteration in range(4):
        z = encoder(chart.tokens, imu, rgb=rgb, lidar=lidar)
        refined = updater(dec, chart.with_state(tokens=z), data, torch.arange(k), steps=2)
        pred = solver(torch.eye(4, dtype=D),
                      decoder=dec,
                      submap=refined,
                      lidar=cloud,
                      P_rel=torch.eye(6, dtype=D) * .1,
                      lidar_sigma=.12)
        pose_loss = se3_log(se3_inv(truth) @ pred).square().sum()
        geom_loss = (dec(refined, probe).sdf - .012).square().mean()
        loss = pose_loss + geom_loss
        losses.append(loss.item())
        poses.append(pose_loss.item())
        geoms.append(geom_loss.item())
        if iteration == 0:
            for name, p in [('rgb', encoder.rgb.weight), ('lidar', encoder.lidar[0].weight),
                            ('decoder', dec.U), ('eta', updater.logit_eta),
                            ('damping', updater.raw_damping)]:
                g = torch.autograd.grad(pose_loss, p, retain_graph=True)[0]
                grads[name] = g.norm().item()
                assert g.isfinite().all() and grads[name] > 0
        if iteration < 3:
            opt.zero_grad()
            loss.backward()
            assert all(p.grad is None or p.grad.isfinite().all() for p in params)
            opt.step()
    for values in (losses, poses, geoms):
        assert all(a > b for a, b in zip(values, values[1:])), values
    with torch.no_grad():
        for obs in [dict(rgb=rgb), dict(lidar=lidar), {}]:
            assert encoder(None, imu, **obs).isfinite().all()
        duplicate = (rgb[0].repeat(2, 1), rgb[1].repeat(2))
        assert torch.allclose(encoder(None, imu, rgb=rgb, lidar=lidar),
                              encoder(None, imu, rgb=duplicate, lidar=lidar),
                              atol=1e-12)
    return dict(outer_loss=losses, pose_loss=poses, geometry_loss=geoms, pose_gradient_norm=grads)


def test_fusion():
    seed(602)
    x = torch.rand(120, 3, dtype=D) * 4 - 2
    x[:, 0] *= 5  # 20 m longitudinal extent
    x[:, 1] *= .2
    x[:, 2] = 0
    nz = torch.zeros_like(x)
    nz[:, 2] = 1
    side = torch.rand(120, 3, dtype=D) * 4 - 2
    side[:, 0] *= 5
    side[:, 1] = torch.where(side[:, 1] > 0, 2., -2.)
    side[:, 2] = 1.4 + .15 * side[:, 2]
    ny = torch.zeros_like(side)
    ny[:, 1] = -side[:, 1].sign()
    eye = torch.eye(6, dtype=D)
    # Correlated anisotropic IMU covariance makes the S^T H S test nontrivial.
    L = torch.tril(torch.randn(6, 6, dtype=D) * .05) + eye
    P = L @ L.T
    result = {}
    for name, points, n, basis in [('plane', x, nz, [0, 1, 5]),
                                   ('corridor', torch.cat((x, side)), torch.cat((nz, ny)), [0])]:
        J = (n[:, None] @ motion_jacobian(points)).squeeze(1)
        H = J.T @ J
        values, U, weak = extract_weak_subspace(H, P)
        assert weak.shape == (6, len(basis))
        q = torch.linalg.qr(weak).Q
        angle = torch.linalg.svdvals(q.T @ eye[:, basis]).min().clamp(-1, 1).acos().rad2deg()
        assert angle < 1
        assert torch.allclose(U @ values.diag() @ U.T, L.T @ H @ L, atol=1e-10)
        result[name] = dict(angle_deg=angle.item(), eigenvalues=values.tolist())
    world = torch.rand(60, 3, dtype=D) * 2 - 1
    world[:, 2] += 5
    K = array([[230., 0., 160.], [0., 230., 120.], [0., 0., 1.]])
    uv, _ = project(world, K)
    # Encode the floor and two opposing walls, then use the same decoded
    # LiDAR measurements in the baseline and the projected RGB+LiDAR solve.
    along = torch.arange(-105, 106, dtype=D) * .1
    floor = torch.cartesian_prod(along, torch.arange(-5, 6, dtype=D) * .1, array([0.]))
    walls = torch.cartesian_prod(along, array([-2., 2.]), torch.arange(9, 20, dtype=D) * .1)
    centers = torch.cat((floor, walls))
    normals = torch.zeros_like(centers)
    normals[:len(floor), 2] = 1.
    normals[len(floor):, 1] = -walls[:, 1].sign()
    dec = ImplicitTokenDecoder().double()
    chart, _ = plane(dec, centers, normals, (centers * normals).sum(-1))
    sensor = dict(decoder=dec, submap=chart, lidar=points, lidar_sigma=.05)
    initial = se3_exp(array([.25, .027, -.031, .003, -.001, .002]))
    solver = DifferentiablePoseSolver(iterations=4, damping=.001)
    with torch.no_grad():
        pose = solver(initial, **sensor)
        corrected = solver(pose, rgb=(world, uv, K), weak_basis=weak, P_rel=P, **sensor)
    change = se3_log(corrected @ se3_inv(pose))
    before = pose[0, 3].abs().item()
    error = corrected[0, 3].abs().item()
    strong_translation = change[1:3].abs().max().item()
    strong_rotation = change[3:].norm().item()
    baseline_strong = se3_log(pose)[1:].abs().max().item()
    assert before > .2 and baseline_strong < 1e-6
    assert error < .5 * before and strong_translation < .001 and strong_rotation < 1e-6
    result.update(before_m=before,
                  after_m=error,
                  strong_translation_m=strong_translation,
                  strong_rotation_rad=strong_rotation,
                  lidar_baseline_strong_max=baseline_strong)
    return result


def test_pggo():
    masks = [(1, {}, ['110000', '110000', '111000', '111100', '111110', '111111']),
             (2, {}, ['111000', '111000', '111000', '111100', '111110', '111111']),
             (3, dict(front=2), ['110000', '110000'] + ['111111'] * 4),
             (4, dict(front=2,
                      back=2), ['110000', '110000', '111111', '111111', '000011', '000011'])]
    pggo = TokenPGGO(window=16, alpha=.55).double()
    for mode, args, expected in masks:
        frames = torch.arange(6).repeat_interleave(2)
        mask = build_mode_mask(mode, frames, **args)
        truth = torch.tensor([[x == '1' for x in s] for s in expected])
        assert torch.equal(mask, truth.repeat_interleave(2, 0).repeat_interleave(2, 1))
        # Perturb every forbidden key for each query and exercise actual attention.
        features = torch.randn(12, 64, dtype=D)
        original = pggo.attend(features, frames, mode, **args)
        for i in range(0, 12, 2):
            masked = features + 3 * torch.randn_like(features) * (~mask[i, :, None])
            assert torch.allclose(original[i],
                                  pggo.attend(masked, frames, mode, **args)[i],
                                  atol=1e-12)
    axis = torch.arange(-1, 2, dtype=D)
    patch = torch.cartesian_prod(axis, axis, array([0.])) * .1
    patches = [
        patch, patch[:, [2, 0, 1]] + array([.7, 0, 0]), patch[:, [1, 2, 0]] + array([0, .7, 0])
    ]
    centers = torch.cat(patches)
    normals = torch.eye(3, dtype=D)[[2, 0, 1]].repeat_interleave(len(patch), 0)
    offsets = (centers * normals).sum(-1)
    dec = ImplicitTokenDecoder().double()
    ref, _ = plane(dec, centers, normals, offsets)
    # Spatially varying appearance in the null space of U supplies an
    # independent descriptor seam without changing the three exact planes.
    texture = torch.sin(centers @ torch.randn(3, 64, dtype=D))
    texture = texture - (texture @ dec.U.T) @ torch.linalg.pinv(dec.U).T
    ref = ref.with_state(tokens=ref.tokens + texture)
    disturbed = se3_exp(array([.024, -.017, .020, .035, -.044, .021]))
    moving = ref.with_state(anchor=disturbed)
    rec = []
    for step in range(6):
        r, n, d, ok, _ = seam(dec, moving, ref, centers)
        assert ok.all()
        rec.append(
            dict(pose=se3_log(moving.anchor).norm().item(),
                 sdf_m=r.abs().mean().item(),
                 normal_chord=n.norm(dim=-1).mean().item(),
                 descriptor=d.norm(dim=-1).mean().item()))
        if step < 5:
            _, moving = pggo(dec, [ref, moving], [(0, 1)], iterations=1)
    for key in ('pose', 'sdf_m', 'normal_chord', 'descriptor'):
        assert all(a[key] > b[key] for a, b in zip(rec, rec[1:])), rec
    token_update = (moving.tokens - ref.tokens).abs().max().item()
    assert token_update > 0
    # A middle graph node receives both neighboring condition charts.
    out = pggo(dec, [ref, ref.with_state(anchor=disturbed), ref], [(0, 1), (1, 2)],
               iterations=1,
               fixed=(0, 2))
    assert se3_log(out[1].anchor).norm() < se3_log(disturbed).norm()
    return dict(modes=[1, 2, 3, 4], iterations=rec, max_token_update=token_update)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed(0)
    models = [
        ImplicitTokenDecoder(),
        MetricGCA(),
        TokenTTTUpdater(),
        TokenPGGO(),
        DifferentiablePoseSolver()
    ]
    counts = {
        type(m).__name__: sum(p.numel() for p in m.parameters() if p.requires_grad)
        for m in models
    }
    counts['decoder_plus_gca'] = counts['ImplicitTokenDecoder'] + counts['MetricGCA']
    summary = dict(device='cpu',
                   torch=str(torch.__version__),
                   threads=torch.get_num_threads(),
                   parameter_counts=counts,
                   tests={})
    tests = [
        test_plane, test_transport, test_locality, test_ray, test_meta, test_fusion,
        lambda: benchmark(ROOT), test_pggo
    ]
    for i, test in enumerate(tests, 1):
        seed(100 + i)
        start = perf_counter()
        result = test()
        key = 'test_7_oq01' if i == 7 else test.__name__
        summary['tests'][key] = dict(passed=True, seconds=perf_counter() - start, metrics=result)
        print(f'PASS {i}/8 {key}', json.dumps(result, allow_nan=False), flush=True)
    summary['passed'] = True
    path = ROOT / 'runs/token-field-phase0-verify/summary.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n')
    print(path, counts, flush=True)


if __name__ == '__main__':
    main()
