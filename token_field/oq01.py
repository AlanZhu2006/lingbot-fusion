"""Held-out OQ01 first-return benchmark. Only A initializes the map. Only B
adapts it. The same uniformly sampled C rays and fixed physical search range
are used for every arm, including rays whose direction has no map support.
"""
import json
import time
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from .field import SubmapTokenField, ImplicitTokenDecoder
from .ttt import TokenTTTUpdater, Evidence


def scan_triplet(root):
    route = root / 'runs/long-oxford'
    visit = next(e for e in json.loads((root / 'runs/late-loop/visits.json').read_text())['events']
                 if e['name'] == 'c302_b217_a036')
    poses = np.loadtxt(route / 'fast/poses.txt')
    files = sorted((route / 'rate10/fast/deskew').glob('*.bin'))
    assert np.array_equal([int(p.stem) for p in files], poses[:, -1])
    times = np.array(visit['times'])[[0, 4, 6]]
    rows = np.searchsorted(poses[:, 0], times, side='right') - 1
    ids = poses[rows, -1].astype(int)
    assert len(set(ids)) == 3 and np.all(np.diff(rows) > 0)
    # Same T_world_camera as Route.cw at the first synchronized shutter.
    archive = root / 'runs/late-loop/events' / visit['name'] / 'input.npz'
    with np.load(archive) as event:
        anchor = event['poses'][0].astype('d')
    scans, origins = [], []
    for i in rows:
        raw = np.fromfile(files[i], '<f4').reshape(-1, 4)[:, :3]
        r = np.linalg.norm(raw, axis=1)
        p = raw[(r > .7) & (r < 45)]
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(poses[i, 4:8]).as_matrix()
        T[:3, 3] = poses[i, 1:4]
        T = np.linalg.solve(anchor, T)
        scans.append(p @ T[:3, :3].T + T[:3, 3])
        origins.append(T[:3, 3])
    return scans, origins, ids, anchor


def measurement_normals(points, origin):
    # 16-neighbor transient TLS planes. Reject line-like and nonplanar fits.
    distance, idx = cKDTree(points).query(points, k=16)
    patch = points[idx]
    dx = patch - patch.mean(1, keepdims=True)
    eig, axes = np.linalg.eigh(dx.transpose(0, 2, 1) @ dx)
    n = axes[:, :, 0]
    n *= np.where((n * (origin - points)).sum(1) < 0, -1., 1.)[:, None]
    quality = 1 - eig[:, 0] / np.maximum(eig[:, 1], 1e-12)
    reliable = (quality > .85) & (eig[:, 1] > .025 * eig[:, 2]) & (distance[:, -1] < .8)
    return n, quality, reliable


@torch.no_grad()
def benchmark(root):
    start = time.perf_counter()
    scans, origins, ids, anchor = scan_triplet(root)
    rng = np.random.default_rng(710)
    dec = ImplicitTokenDecoder()
    tt = TokenTTTUpdater(eta=.8, damping=.001)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
    a, b, c = scans
    n, conf, good = measurement_normals(a, origins[0])
    points, n, conf = a[good], n[good], conf[good]
    h = .1
    vox, ix, count = np.unique(np.floor(points / h).astype(int),
                               axis=0,
                               return_inverse=True,
                               return_counts=True)
    centers = (vox + .5) * h
    # Fit the 4 affine coefficients of each token using A only. Throw away
    # the transient hit positions and normals after initialization.
    normals = np.zeros_like(centers)
    np.add.at(normals, ix, n)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-9)
    dist = ((centers[ix] - points) * normals[ix]).sum(1)
    bias = np.bincount(ix, dist) / count / h
    coeff = tensor(np.column_stack((bias, normals, np.zeros((len(count), 12)))))
    z = coeff @ torch.linalg.pinv(dec.U).T
    support = tensor(np.column_stack((count, np.bincount(ix, conf) / count)))
    chart = SubmapTokenField(tensor(anchor), tensor(centers), h, z, support)
    nb, _, okb = measurement_normals(b, origins[1])
    ids_b = rng.permutation(np.flatnonzero(okb))
    yb = tensor(b[ids_b])
    valid = torch.cat([dec.sdf(chart, q)[1] for q in yb.split(512)])
    use = ids_b[valid.numpy()][:512]
    y, n = tensor(b[use]), tensor(nb[use])
    offset = torch.where(torch.arange(len(y)) % 2 == 0, .035, -.035)
    band = y + offset[:, None] * n
    touched = torch.cat([chart.neighbors(q)[1] for q in (y, band)]).unique()
    data = Evidence(hits=(y, .06), band=(y, n, offset, .06))
    assert len(touched) > 0 and len(y) >= 64
    fit_setup = time.perf_counter() - start

    # Sample before testing map support or normal reliability.
    ids_c = rng.choice(len(c), size=min(len(c), 512), replace=False)
    delta = tensor(c[ids_c] - origins[2])
    ranges = delta.norm(dim=-1)
    dirs = delta / ranges[:, None]
    o = tensor(origins[2]).expand_as(dirs)
    nc, _, okc = measurement_normals(c, origins[2])
    nc, okc = tensor(nc[ids_c]), torch.from_numpy(okc[ids_c])
    results = []
    for j in (0, 1, 3):
        start = time.perf_counter()
        refined = tt(dec, chart, data, touched, steps=j)
        adapted = time.perf_counter()
        # Fixed 5 cm bracket spacing across the entire measurement range.
        roots, masks = zip(*(dec.ray_first_hit(refined, p, d, .7, 45., 887)
                             for p, d in zip(o.split(32), dirs.split(32))))
        t, hit = torch.cat(roots), torch.cat(masks)
        assert hit.sum() >= 10 and (hit & okc).sum() >= 10
        errors = (t[hit] - ranges[hit]).abs() * 100
        kept = hit & okc
        normals = dec(refined, o[kept] + t[kept, None] * dirs[kept]).normal
        angle = (normals * nc[kept]).sum(-1).clamp(-1, 1).acos().rad2deg()
        record = dict(steps=j,
                      hits=int(hit.sum()),
                      normal_pairs=int(kept.sum()),
                      coverage_pct=float(hit.float().mean() * 100),
                      mae_cm=errors.mean().item(),
                      median_cm=errors.quantile(.5).item(),
                      mean_oriented_normal_deg=angle.mean().item(),
                      update_s=adapted - start,
                      score_s=time.perf_counter() - adapted)
        assert all(np.isfinite(v) for v in record.values())
        results.append(record)
    return dict(frames=[36, 217, 302],
                scan_ids=ids.tolist(),
                filtered_scan_sizes=list(map(len, scans)),
                cells=len(z),
                b_hits=len(y),
                touched_cells=len(touched),
                c_rays=len(dirs),
                setup_s=fit_setup,
                ray_interval_m=[.7, 45.],
                bracket_samples=887,
                arms=results)
