"""Gate 1B-0 OQ01 physics, persistent surface comparison, and revisit probe."""
import argparse
import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from . import ImplicitTokenDecoder, SubmapTokenField, Evidence, TokenTTTUpdater
from .dinov2 import load_model
from .gate1a_eval import Packet, matches, source_points
from .gate1b0_pack import SIDECAR, transform
from .se3 import se3_exp, se3_inv, so3_log, transform_points
from .xview_ttt import (B_left, G_i, RayProfile, View, VisualEvidence, Warp, adjoint, coupled_step,
                        geometry_factors, polish_relative_pose, project, visible_points)


def atomic_json(path, data):
    tmp = path.with_suffix('.json.partial')
    with tmp.open('w') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def array(t):
    return t.detach().cpu().numpy()


def take(x, limit, seed):
    return np.random.default_rng(seed).choice(len(x), min(len(x), limit), replace=False)


def pose_error(T, gt):
    translation = (se3_inv(T)[:3, 3]-se3_inv(gt)[:3, 3]).norm()
    rotation = so3_log(T[:3, :3]@gt[:3, :3].T).norm()
    return dict(translation_cm=float(100*translation), rotation_deg=math.degrees(float(rotation)))


def nominal_prior(K):
    return torch.diag(K.new_tensor([.1]*3+[math.radians(1.)]*3).square())


def plane_normals(x):
    if len(x) < 3:
        return np.zeros((len(x), 3)), np.zeros(len(x), bool)
    _, j = cKDTree(x).query(x, k=min(32, len(x)))
    centered = x[j]-x[j].mean(1, keepdims=True)
    v, V = np.linalg.eigh(centered.transpose(0, 2, 1)@centered)
    return V[:, :, 0], (v[:, 0] < .15*v[:, 1]) & (v[:, 1] > .025*v[:, 2])


class Inputs:
    def __init__(self, packet, model, device):
        self.p, self.model = packet, model
        self.K = torch.as_tensor(packet.K, dtype=torch.float32, device=device)
        self.cache = {}
        if packet.manifest['has_lio']:
            self.side = np.frombuffer(packet.read('lio/sidecar.bin'), SIDECAR)
            self.lio = np.loadtxt(packet.tar.extractfile('lio/poses.txt'))
            self.slerp = Slerp(self.lio[:, 0], Rotation.from_quat(self.lio[:, 4:8]))

    def view(self, name):
        if name not in self.cache:
            rgb = self.p.rgb(name)
            image = torch.from_numpy(rgb).permute(2, 0, 1).to(self.K.device)
            dino = self.model.extract_features(image)['patch_last']
            assert dino.shape == (36, 48, 768) and dino.isfinite().all()
            gray = self.K.new_tensor(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))[..., None]/255
            self.cache[name] = View(gray, dino)
        return self.cache[name]

    def pose(self, name, mode):
        return self.K.new_tensor(self.p.frames[name]['T_world_cam' if mode == 'tls' else 'T_lio_cam'])

    def obs(self, name, mode):
        if mode == 'tls':
            return self.K.new_tensor(self.p.arrays('observed/'+name+'.npz')['xyz'])
        with self.p.arrays(f"lio/{self.p.frames[name]['scan']}.npz") as scan:
            T = np.linalg.inv(self.p.frames[name]['T_lio_cam'])@scan['T_world_lidar']
            x = self.K.new_tensor(transform(scan['xyz'], T))
        uv, _ = project(x, self.K)
        return x[(x[:, 2] > .5) & ((uv >= 0) & (uv < self.K.new_tensor([671, 503]))).all(-1)]

    def prior(self, a, b, mode):
        if mode == 'tls':
            return nominal_prior(self.K)
        # Independent endpoint approximation: covariance of Ad(T_BW)(xi_A-xi_B).
        # Transport the predicted mixed tangent to the posterior nominal state
        # before converting it to a common camera left twist.
        S = adjoint(se3_inv(self.pose(b, mode)).double())
        total = torch.zeros_like(S)
        for name in (a, b):
            row = self.side[self.p.frames[name]['lio_prior_row']]
            p, q = np.split(row['post_imu'], [3])
            R = S.new_tensor(Rotation.from_quat(q).as_matrix())
            pred = S.new_tensor(Rotation.from_quat(row['prior_imu'][3:]).as_matrix())
            B = S@B_left(R, S.new_tensor(p))@G_i(so3_log(pred.T@R))
            total += B@S.new_tensor(row['P_minus'].copy())@B.T
        total = .5*(total+total.T)
        torch.linalg.cholesky(total)
        return total.to(self.K)

    def geometry(self, w, mode):
        a = w['frames'][-1]
        C = np.linalg.inv(self.p.frames[a]['T_world_cam' if mode == 'tls' else 'T_lio_cam'])
        observations = []
        for i in w['scans']:
            if mode == 'tls':
                with self.p.arrays(f'scans/{i}.npz') as f:
                    assert (f['ring']%4 == 0).all()
                    observations.append(transform(f['world'], C))
            else:
                with self.p.arrays(f'lio/{i}.npz') as f:
                    observations.append(transform(f['xyz'], C@f['T_world_lidar']))
        xyz = np.concatenate(observations)
        return xyz[np.linalg.norm(xyz, axis=1) < 32]

    def scoring(self, w, mode, limit):
        a, i = w['frames'][-1], w['scans'][-1]
        with self.p.arrays(f'scoring/{i}.npz') as f:
            assert (f['ring']%4 != 0).all()
            ids = take(f['ring'], limit, 710+i)
            ranges = np.linalg.norm(f['raw'][ids], axis=1)
            if mode == 'tls':
                inv = np.linalg.inv(self.p.frames[a]['T_world_cam'])
                origins = transform(f['origin'][ids], inv)
                dirs = ((f['world'][ids]-f['origin'][ids])@inv[:3, :3].T)/ranges[:, None]
            else:
                inv = np.linalg.inv(self.p.frames[a]['T_lio_cam'])
                times = float(f['start'])+f['offset'][ids].astype('f8')
                pose = self.lio
                pos = np.stack([np.interp(times, pose[:, 0], col) for col in pose[:, 1:4].T], 1)
                origins = transform(pos, inv)
                dirs = self.slerp(times).apply(f['raw'][ids])@inv[:3, :3].T/ranges[:, None]
            return self.K.new_tensor(origins), self.K.new_tensor(dirs), ranges


def mls(x, K, spacing=.20):
    """Occupied half-offset centers; radius .8 m fit from voxel sufficient statistics."""
    grid, ix, counts = np.unique(np.floor(x/spacing).astype('i4'), axis=0,
                                 return_inverse=True, return_counts=True)
    ctr = (grid+.5)*spacing
    moments = np.concatenate([np.ones((len(x), 1)), x, (x[:, :, None]*x[:, None]).reshape(-1, 9)], axis=1)
    sums = np.stack([np.bincount(ix, v) for v in moments.T], axis=1)
    pairs = cKDTree(ctr).sparse_distance_matrix(cKDTree(ctr), .8, output_type='coo_matrix')
    pairs.data.fill(1)
    local = pairs.tocsr()@sums
    count = local[:, 0]
    mean = local[:, 1:4]/count[:, None]
    cov = local[:, 4:].reshape(-1, 3, 3)/count[:, None, None]-mean[:, :, None]*mean[:, None]
    eig, axes = np.linalg.eigh(cov)
    keep = (count >= 8) & (eig[:, 0] < .15*eig[:, 1]) & (eig[:, 1] > .025*eig[:, 2])
    normal = axes[:, :, 0]
    normal *= np.where((mean*normal).sum(1) > 0, -1., 1.)[:, None]
    decoder = ImplicitTokenDecoder().to(K)
    with torch.no_grad():
        decoder.U.copy_(torch.eye(16, 64, device=K.device, dtype=K.dtype))
    decoder.requires_grad_(False)
    centers = K.new_tensor(ctr[keep])
    tokens = K.new_zeros(len(centers), 64)
    tokens[:, :1] = K.new_tensor(((ctr-mean)*normal).sum(1)[keep, None]/spacing)
    tokens[:, 1:4] = K.new_tensor(normal[keep])
    support = np.stack((count, np.sqrt(eig[:, 0].clip(0))), 1)
    return decoder, SubmapTokenField(torch.eye(4, device=K.device), centers, spacing,
                                     tokens, K.new_tensor(support[keep]))


def basin(inputs, a, b, poses, limit):
    K = inputs.K
    A, B = inputs.view(a), inputs.view(b)
    x = inputs.obs(a, 'tls')
    reference = se3_inv(inputs.pose(b, 'tls'))@inputs.pose(a, 'tls')
    y = transform_points(reference, x)
    observed = inputs.obs(b, 'tls')
    uv, _ = project(y, K)
    ub, _ = project(observed, K)
    dist, j = cKDTree(array(ub)).query(array(uv))
    supported = K.new_tensor(dist <= 4, dtype=torch.bool) & ((y[:, 2]-observed[j, 2]).abs() < .15)
    r = x.norm(dim=-1)
    keep = supported & (r >= 5) & (r <= 20) & visible_points(x, reference, K, observed)
    x = x[keep]
    x = x[take(x, limit, 37)]
    w = Warp(x, K, A)
    radii = x.norm(dim=-1)
    offsets = np.linspace(-1, 1, 81)
    records = {}
    valid = w.ok.clone()
    curves = {}
    for label, T in poses.items():
        costs = {k:[] for k in ('zncc','dino')}
        for d in offsets:
            for mode in costs:
                res, _, ok = w.target(radii+d, T, B, mode, None)
                valid &= ok
                costs[mode].append(res.square().mean(-1) if mode == 'zncc' else res.square().sum(-1))
        curves[label] = {k:torch.stack(values, 1) for k, values in costs.items()}
    for label, rec in curves.items():
        rec['combined'] = .5*(rec['zncc']+rec['dino'])
        records[label] = {}
        for k, curve in rec.items():
            c = array(curve[valid])
            def success(ix):
                return float((abs(offsets[ix]) <= .100001).mean()) if len(ix) else None
            # Neighbor descent for every starting depth. Pointer doubling
            # reaches the local minimum in at most ceil(log2(81)) gathers.
            grid = np.arange(len(offsets))
            neighbors = np.stack((grid,(grid-1).clip(min=0),(grid+1).clip(max=80)),1)
            choice = c[:,neighbors].argmin(2)
            minimum = neighbors[grid[None],choice]
            for _ in range(7):
                minimum = np.take_along_axis(minimum,minimum,axis=1)
            good = abs(offsets[minimum]) <= .100001
            width = np.zeros(len(c))
            if len(c):
                left = np.cumprod(good[:,40::-1],axis=1).sum(1)
                right = np.cumprod(good[:,40:],axis=1).sum(1)
                width = np.maximum(left+right-2,0)*.025
            result = dict(rays=len(c), global_within_10cm=success(c.argmin(1)),
                          mean_contiguous_width_m=float(width.mean()) if len(width) else None,
                          success_by_initial_offset=good.mean(0).tolist() if len(c) else [None]*81)
            for n in (10,20):
                result[f'from_pm{n*2.5:g}cm'] = float(good[:,[40-n,40+n]].mean()) if len(c) else None
            records[label][k] = result
    return records


def metrics(pred, reference):
    hit = np.isfinite(pred)
    error = abs(pred[hit]-reference[hit])
    capped = np.ones(len(pred))
    capped[hit] = error.clip(max=1.)
    return dict(rays=len(pred), hits=int(hit.sum()), coverage_pct=100*float(hit.mean()) if len(hit) else None,
                all_ray_capped_mean_m=float(capped.mean()) if len(capped) else None,
                success_pct={str(cm):100*float((error < cm/100).sum())/len(pred) if len(pred) else None
                             for cm in (5,10,15)},
                conditional_m={k:float(f(error)) if len(error) else None for k, f in
                               [('median',np.median),('mean',np.mean),('p90',lambda x:np.percentile(x,90))]})


def score_arms(predictions, reference, wall):
    # JSON checkpoints store binary64 numbers. Accumulate fresh and resumed
    # metrics in the same precision, including conditional means/quantiles.
    reference = np.asarray(reference, dtype=np.float64)
    base_error = abs(predictions['b7_mls']-reference)
    strata = dict(easy_lt3cm=base_error < .03, easy_lt3cm_wall_proxy=(base_error < .03) & wall,
                  headroom_5_to_30cm=(base_error >= .05)&(base_error <= .30),
                  tail_gt30cm=base_error > .30, other_3_to_5cm=(base_error >= .03)&(base_error < .05),
                  baseline_miss=~np.isfinite(base_error))
    return {arm:dict(primary=metrics(p, reference), diagnostic_by_mls_error={
        k:metrics(p[ids], reference[ids]) for k, ids in strata.items()}) for arm,p in predictions.items()}


def experiment(inputs, w, smoke):
    a = w['frames'][-1]
    previous = w['frames'][-2::-1]
    K, A = inputs.K, inputs.view(a)
    modes = ['tls', 'lio'] if inputs.p.manifest['has_lio'] else ['tls']
    targets = {b:{} for b in previous}
    geometry, errors, logs = {}, {}, {}
    for mode in modes:
        xyz = inputs.geometry(w, mode)
        decoder, chart = mls(xyz, K)
        # All online source points come from the last completed observed scan.
        current = inputs.geometry(dict(w, scans=w['scans'][-1:]), mode)
        obs = K.new_tensor(current)
        pix, _ = project(obs, K)
        obs = obs[(obs[:, 2] > .5) & ((pix >= 0) & (pix < K.new_tensor([671,503]))).all(-1)]
        stages = {}
        for b in previous:
            raw = se3_inv(inputs.pose(b, mode))@inputs.pose(a, mode)
            target = inputs.view(b)
            points = obs[take(obs, 1600 if smoke else 4096, 831)]
            polished, history = polish_relative_pose(points, A, target, K, raw, inputs.prior(a,b,mode),
                                                     target_xyz=None)
            stages[b] = (raw, polished, target)
            targets[b].update({mode:raw, mode+'_polished':polished})
            truth = se3_inv(inputs.pose(b, 'tls'))@inputs.pose(a, 'tls')
            logs[f'{mode}/{b}'] = dict(iterations=history, initial=pose_error(raw,truth),
                                        polished=pose_error(polished,truth))
        budget = 96 if smoke else 512
        depth = obs.norm(dim=-1)
        visible = obs[(depth > 3) & (depth < 25)]
        ids = take(visible, budget*2, 717)
        directions = torch.nn.functional.normalize(visible[ids], dim=-1)
        # Geometry evidence sampled once, completely independently of evaluation rays.
        y = K.new_tensor(xyz[take(xyz, budget, 232)])
        field = decoder(chart, y)
        y, n = y[field.valid_mask], field.normal[field.valid_mask]
        signs = torch.where(torch.arange(len(y), device=y.device)%2 == 0, .05, -.05).to(K)
        geo = Evidence(hits=(y,.025), band=(y,n,signs,.035), eikonal=y)
        o, d, ref = inputs.scoring(w, mode, 64 if smoke else 512)
        query = RayProfile(chart, o, d)
        predictions = {}
        def readout(arm, state):
            t, hit = query.trace(state, decoder)
            predictions[arm] = np.where(array(hit), array(t), np.nan)
        readout('b7_mls', chart)
        groups, _ = geometry_factors(decoder, chart, geo)
        touched = torch.cat([g.cell for g in groups]).unique()
        updater = TokenTTTUpdater().to(K)
        readout('geo_only_ttt', updater(decoder, chart, geo, touched, steps=3))
        for polished in (False, True):
            suffix = '_polished' if polished else ''
            views = [(stages[b][int(polished)], stages[b][2]) for b in previous]
            alternate = [(stages[b][int(not polished)], stages[b][2]) for b in previous]
            vis = VisualEvidence(decoder, chart, directions, A, views, K, alternate)
            tag = mode+suffix
            logs[tag] = dict(candidate_rays=len(directions), visual_rays=len(vis.initial),
                             ray_ids=vis.ray_ids.tolist(), descent={})
            refined = vis.mvs()
            readout('b7_mvs'+suffix, vis.fuse_mvs(chart, refined))
            logs[tag]['mvs_samples_per_ray'] = 27
            for shuffled in (False, True):
                arm = 'shuffled_vis_ttt' if shuffled else 'coupled_geo_vis_ttt'
                state = chart
                descent = []
                for step in range(1, 4):
                    state, costs = coupled_step(decoder, state, geo, lambda s:vis.evaluate(s,shuffled))
                    descent.append(costs)
                    if step in (1,3):
                        readout(f'{arm}_{step}'+suffix, state)
                logs[tag]['descent'][arm] = descent
        # Score-only diagnostics after all arms have completed. The wall proxy
        # uses predicted roots, sparse-plane scatter, incidence and verticality.
        t = K.new_tensor(np.nan_to_num(predictions['b7_mls']))
        root = o+t[:,None]*d
        surf = decoder(chart, root)
        basis = decoder.sdf_basis_rows(chart, root)
        scatter = torch.zeros_like(t).index_add(0,basis.query,basis.weight*chart.support[basis.cell,1])
        up = inputs.pose(a,mode)[2,:3]
        wall = array((t > 0) & ((surf.normal@up).abs() < .3) & ((-surf.normal*d).sum(-1) > .65)
                     & (scatter <= .025))
        _, endpoint_support = decoder.sdf(chart, o+K.new_tensor(ref)[:,None]*d)
        logs[mode]['heldout_endpoint_support_pct'] = 100*float(endpoint_support.float().mean())
        geometry[mode] = score_arms(predictions, ref, wall)
        if logs[mode]['ray_ids'] != logs[mode+'_polished']['ray_ids']:
            raise RuntimeError('pose ablations require identical visual training rays')
        errors[mode] = (predictions, ref, wall)
    physics = {b:basin(inputs, a, b, targets[b], 64 if smoke else 512) for b in previous}
    return dict(block=w['id'], split=w['split'], scans=w['scans'], depth_basin=physics, geometry=geometry, optimization=logs), errors


def revisit(inputs, pair):
    a,b = [pair[k] for k in ('a','b')]
    K, A, B = inputs.K, inputs.view(a), inputs.view(b)
    with inputs.p.arrays('revisit_surface/'+a+'.npz') as scan:
        x = K.new_tensor(scan['xyz'])
    uv, _ = project(x, K)
    ids, cells = source_points({'uv':array(uv)}, 48)
    src, xy = matches(A.dino, B.dino, ids, cells)
    gt = se3_inv(inputs.pose(b,'tls'))@inputs.pose(a,'tls')
    fixed = K.new_tensor([.5,0,0,0,math.radians(5),0])
    init = se3_exp(fixed)@gt
    n, keep = plane_normals(array(x))
    n = K.new_tensor(n[keep])
    xx = x[keep]
    prior = torch.diag(K.new_tensor([.5]*3+[math.radians(5)]*3).square())
    def refine(T):
        result, history = polish_relative_pose(xx,A,B,K,T,prior,normals=n,rotation_landmarks=False)
        return dict(**pose_error(result,gt), iterations=history)
    rec = dict(a=a,b=b,matches=len(src),pnp_inliers=0,pnp=None,from_pnp=None,
               prior=pose_error(init,gt),from_prior=refine(init))
    if len(src) >= 6:
        cv2.setRNGSeed(1126)
        ok, rv,tv,inliers = cv2.solvePnPRansac(array(x)[src].astype('f8'),xy.astype('f8'),array(K).astype('f8'),
            None, iterationsCount=1000,reprojectionError=12.,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
        if ok and inliers is not None and len(inliers)>=6:
            T = torch.eye(4, device=K.device, dtype=K.dtype)
            T[:3,:3] = K.new_tensor(cv2.Rodrigues(rv)[0])
            T[:3,3] = K.new_tensor(tv.ravel())
            rec.update(pnp_inliers=len(inliers), pnp=pose_error(T,gt), from_pnp=refine(T))
    return rec


def evaluate(args):
    gpu = args.device == 'cuda'
    if gpu and not os.getenv('SLURM_JOB_ID'):
        raise RuntimeError('GPU execution requires a Slurm allocation')
    if not gpu and (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized()):
        raise RuntimeError('CPU execution requires hidden and uninitialized CUDA')
    cv2.setNumThreads(1)
    torch.set_num_threads(2 if not gpu else 1)
    torch.random.default_generator.manual_seed(712)
    packet = Packet(args.data)
    m = packet.manifest
    if not args.smoke and (not m['has_lio'] or m['smoke_packet']):
        raise ValueError('full evaluation requires the complete sparse replay and revisit slice')
    out = dict(device=args.device, smoke=args.smoke, has_lio=m['has_lio'], windows=[], revisit={},
               protocol=dict(primary='mean absolute range error on all nominated rays, capped at 1 m, miss=1 m',
                             stratification='retrospective on B7-MLS error, for diagnostics only',
                             prior=m.get('lio_covariance'), visual_evaluation_budget='27 cost evaluations per modality, target and ray; MVS 27 samples, TTT at most 3 x (1 linearization + 8 trials)',
                             depth_basin='TLS measured source depth, common valid strips',
                             geometry='fixed MLS lattice; shared visual rays and 30 cm search bound; fresh 48-ring readout'))
    inputs = Inputs(packet, load_model(args.dino).to(args.device), args.device)
    checkpoint = getattr(args, 'checkpoint', None)
    key = [m['schema'], str(args.data.resolve()), args.data.stat().st_size, args.smoke, args.device,
           os.getenv('SOURCE_SHA256'), os.getenv('UPLOAD_SHA256')]
    saved = dict(key=key, windows={}, pairs={})
    if checkpoint and checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved['key'] != key:
            raise ValueError('checkpoint does not match sealed inputs')
    def commit():
        if checkpoint:
            atomic_json(checkpoint, saved)
        flag = os.getenv('PREEMPT_FILE')
        if flag and Path(flag).exists():
            raise SystemExit(75)
    totals = {}
    out['depth_offsets_m'] = np.linspace(-1,1,81).tolist()
    out['aggregate_scope'] = 'development smoke' if args.smoke else 'all nominated rays in evaluation blocks'
    out['aggregate_blocks'] = []
    for w in m['windows'][:2 if args.smoke else None]:
        if w['id'] in saved['windows']:
            rec, packed = saved['windows'][w['id']]
            errors = {mode:({arm:np.asarray(v,dtype=float) for arm,v in pred.items()},np.asarray(ref),np.asarray(wall,bool))
                      for mode,(pred,ref,wall) in packed.items()}
        else:
            rec, errors = experiment(inputs,w,args.smoke)
            packed = {mode:({arm:[float(t) if np.isfinite(t) else None for t in v]
                             for arm,v in pred.items()},ref.tolist(),wall.tolist()) for mode,(pred,ref,wall) in errors.items()}
            saved['windows'][w['id']] = [rec,packed]
            commit()
        out['windows'].append(rec)
        if args.smoke or w['split'] == 'evaluation':
            out['aggregate_blocks'].append(w['id'])
            for mode, row in errors.items():
                totals.setdefault(mode, []).append(row)
        inputs.cache.clear()
        print('finished spatial block',w['id'],flush=True)
    out['aggregate'] = {mode:score_arms({arm:np.concatenate([p[arm] for p,_,_ in rows]) for arm in rows[0][0]},
                                       np.concatenate([ref for _,ref,_ in rows]),
                                       np.concatenate([wall for _,_,wall in rows])) for mode,rows in totals.items()}
    for regime,pairs in m['revisit'].items():
        out['revisit'][regime] = []
        for p in pairs[:1 if args.smoke else None]:
            pair_id = p['a']+'/'+p['b']
            if pair_id not in saved['pairs']:
                saved['pairs'][pair_id] = revisit(inputs,p)
                commit()
            out['revisit'][regime].append(saved['pairs'][pair_id])
            inputs.cache.clear()
    # Pool basin success over common eligible rays, separately at each lag.
    out['side_camera_basin'] = {}
    for lag in (1,2):
        groups = {}
        for w in out['windows']:
            if w['block'].startswith('cam0') or w['block'] not in out['aggregate_blocks']:
                continue
            b = w['block'][:5]+f'{int(w["block"][5:])-lag:04d}'
            for pose, costs in w['depth_basin'][b].items():
                for kind, row in costs.items():
                    groups.setdefault((pose,kind),[]).append(row)
        summary = {}
        for (pose,kind), rows in groups.items():
            count = sum(r['rays'] for r in rows)
            pooled = {k:sum(r[k]*r['rays'] for r in rows if r['rays'])/count if count else None
                      for k in rows[0] if k not in ('rays','success_by_initial_offset')}
            pooled['success_by_initial_offset'] = (sum(np.asarray(r['success_by_initial_offset'])*r['rays']
                                                   for r in rows if r['rays'])/count).tolist() if count else [None]*81
            summary.setdefault(pose,{})[kind] = dict(rays=count,**pooled)
        out['side_camera_basin'][str(lag)] = summary
    out['revisit_summary'] = {}
    for regime, rows in out['revisit'].items():
        score = {}
        for arm in ('pnp','from_pnp','from_prior'):
            returned = [r[arm] for r in rows if r[arm] is not None]
            score[arm] = dict(pairs=len(rows), returned=len(returned),
                              success_25cm_3deg=sum(r['translation_cm'] < 25 and r['rotation_deg'] < 3
                                                    for r in returned)/len(rows),
                              success_10cm_2deg=sum(r['translation_cm'] < 10 and r['rotation_deg'] < 2
                                                    for r in returned)/len(rows))
        out['revisit_summary'][regime] = score
    packet.tar.close()
    out['cuda_initialized'] = torch.cuda.is_initialized()
    assert out['cuda_initialized'] == gpu
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_json(args.out/'gate1b0_summary.json', out)
    return out


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for opt in ('data','out','dino'):
        cli.add_argument('--'+opt, type=Path, required=True)
    cli.add_argument('--device',choices=('cpu','cuda'),required=True)
    cli.add_argument('--checkpoint',type=Path)
    cli.add_argument('--smoke',action='store_true')
    with torch.no_grad():
        evaluate(cli.parse_args())
