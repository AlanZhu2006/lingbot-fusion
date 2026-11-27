"""Held-out RGB to 3-D localization and labeled-gallery retrieval on the OQ01 packet."""
import argparse
import io
import json
import os
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from .dinov2 import load_model, unit


class Packet:
    def __init__(self, path):
        self.tar = tarfile.open(path, 'r:')
        self.manifest = json.loads(self.read('manifest.json'))
        self.frames = self.manifest['frames']
        self.K = np.array(self.manifest['K'])

    def read(self, name):
        return self.tar.extractfile(name).read()

    def rgb(self, name):
        buf = np.frombuffer(self.read(f'rgb/{name}.jpg'), np.uint8)
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def arrays(self, name):
        return np.load(io.BytesIO(self.read(name)), allow_pickle=False)


def finite(x):
    if not torch.isfinite(x).all():
        raise ValueError('non-finite descriptor or PCA')
    return x


def fit_pca(patches, keys, device):
    # CPU double precision avoids device-specific eigensolver and small eigenvalue drift.
    x = torch.cat([patches[k].reshape(-1, patches[k].shape[-1]) for k in keys]).double()
    mean = x.mean(0)
    x -= mean
    eigen, axes = torch.linalg.eigh(x.T @ x / (len(x)-1))
    return tuple(finite(t.float()).to(device) for t in (mean, axes.flip([1]), eigen.flip([0]).clamp_min(0)))


def spectrum(patches, keys, pca):
    mean, axes, _ = pca
    data = torch.cat([patches[k].reshape(-1, len(mean)) for k in keys]).to(mean.device)
    centered = data - data.mean(0)
    energy = (centered @ axes).square().sum(0).cumsum(0) / centered.square().sum()
    residual = data - mean
    fit_energy = (residual @ axes).square().sum(0).cumsum(0) / residual.square().sum()
    dims = (32, 64, 128, 256, 512)
    return dict(heldout_frames=keys, tokens=len(data),
                variance_retained={d:float(energy[d-1]) for d in dims},
                energy_about_fit_mean={d:float(fit_energy[d-1]) for d in dims})


def project(x, pca, dim, whiten):
    mean, axes, eigen = pca
    y = (x-mean) @ axes[:, :dim]
    if whiten:
        y = y / eigen[:dim].clamp_min(1e-10).sqrt()
    return unit(y)


def source_points(hits, w):
    # One actual measured surface per occupied source patch. The target is the full RGB grid.
    uv = hits['uv']
    cells = np.floor(uv / 14).astype(int)
    patch = cells[:, 0] + w*cells[:, 1]
    err = np.linalg.norm(uv-(14*cells+6.5), axis=1)
    order = np.lexsort((err, patch))
    _, first = np.unique(patch[order], return_index=True)
    ids = order[first]
    return ids, patch[ids]


def matches(a, b, src, cells):
    h, w, d = b.shape
    s = a.reshape(-1, d)[cells] @ b.reshape(-1, d).T
    target = s.argmax(1)
    mask = s.argmax(0)[target] == torch.arange(len(src), device=s.device)
    target = target[mask].cpu().numpy()
    xy = np.c_[target % w, target // w].astype('f4') * 14 + 6.5
    return src[mask.cpu().numpy()], xy


def refine_lk(gray_a, gray_b, a, b):
    if not len(a):
        return np.zeros(0, bool), b
    cfg = dict(winSize=(15,15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
               criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 25, .01))
    refined, valid, _ = cv2.calcOpticalFlowPyrLK(gray_a, gray_b, a, b.copy(), **cfg)
    back, back_valid, _ = cv2.calcOpticalFlowPyrLK(gray_b, gray_a, refined, a.copy(), **cfg)
    good = valid.ravel().astype(bool) & back_valid.ravel().astype(bool)
    good &= np.linalg.norm(back-a, axis=1) < 1.5
    good &= np.linalg.norm(refined-b, axis=1) <= 14
    good &= ((refined >= 0) & (refined < np.array(gray_b.shape[::-1])-1)).all(1)
    return good, refined[good]


def score(src, xy, h_a, h_b, tree, K, gt, fine):
    counts = [0,0]
    if len(src):
        pix, j = tree.query(xy)
        dist = np.linalg.norm(h_a['xyz_world'][src] - h_b['xyz_world'][j], axis=1)
        counts = [int(((pix <= 4) & (dist < t)).sum()) for t in (.25,.50)]
    r = dict(matches=len(src), depth_supported=int((pix<=4).sum()) if len(src) else 0,
             correct_025=counts[0],correct_050=counts[1], inliers=0,
             precision_025=counts[0]/len(src) if len(src) else None,
             precision_050=counts[1]/len(src) if len(src) else None,
             translation_cm=None, rotation_deg=None, success_25cm_3deg=False, success_10cm_2deg=False)
    if len(src) < 6:
        return r
    xyz = np.ascontiguousarray(h_a['xyz_cam'][src], dtype='f8')
    xy = np.ascontiguousarray(xy, dtype='f8')
    cv2.setRNGSeed(1126)
    ok, rv, tv, inliers = cv2.solvePnPRansac(xyz, xy, K, None, iterationsCount=1000,
        reprojectionError=4., confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or inliers is None:
        return r
    j = inliers.ravel()
    if fine and len(j) >= 6:
        rv, tv = cv2.solvePnPRefineLM(xyz[j], xy[j], K, None, rv, tv)
    rot = cv2.Rodrigues(rv)[0]
    if not np.isfinite(rot).all() or not np.isfinite(tv).all():
        return r
    # Camera-center error in source coordinates (inverse of T_target_source).
    cm = float(np.linalg.norm(rot.T @ tv.ravel() - gt[:3,:3].T @ gt[:3,3]) * 100)
    deg = float(np.degrees(np.arccos(np.clip((np.trace(rot.T @ gt[:3,:3])-1)/2,-1,1))))
    r.update(inliers=len(j),translation_cm=cm,rotation_deg=deg,
             success_25cm_3deg=cm<25 and deg<3,success_10cm_2deg=cm<10 and deg<2)
    return r


def aggregate(records):
    n = len(records)
    matches_n = sum(r['matches'] for r in records)
    result = dict(pairs=n, zero_matches=sum(r['matches']==0 for r in records),
                  failed_pnp=sum(r['translation_cm'] is None for r in records),
                  matches=matches_n, success_denominator=n)
    for k in ['translation_cm','rotation_deg','inliers']:
        values = [r[k] for r in records if r[k] is not None]
        result[k] = {op: float(fn(values)) if values else None
                     for op,fn in [('mean',np.mean),('median',np.median)]}
    for k in ['success_25cm_3deg','success_10cm_2deg']:
        result[k] = sum(r[k] for r in records)/n if n else None
    for t in ['025','050']:
        num = sum(r['correct_'+t] for r in records)
        result['precision_'+t] = num/matches_n if matches_n else None
    result['pnp_inlier_fraction'] = sum(r['inliers'] for r in records)/matches_n if matches_n else None
    return result


def retrieval(keys, pairs, negatives, galleries, allowed):
    def sim(a,b):
        return float(keys[a] @ keys[b])
    positives = [r for r in pairs if {r['a'],r['b']} <= allowed]
    pos = [sim(r['a'],r['b']) for r in positives]
    neg = [sim(r['a'],r['b']) for r in negatives if {r['a'],r['b']} <= allowed]
    rows = []
    for r, s in zip(positives,pos):
        ids = [g['b'] for g in galleries[r['a']] if g['b'] in allowed]
        if not ids:
            continue
        scores = [sim(r['a'], k) for k in ids]
        # Conservative ties at a cutoff.
        rows.append(dict(query=r['a'],positive=r['b'],rank=1+int(np.sum(np.asarray(scores)>=s)),
                         candidates=1+len(ids),positive_cosine=s,distractors=dict(zip(ids,scores))))
    auc = None
    if pos and neg:
        u = rankdata(pos + neg)[:len(pos)].sum() - len(pos)*(len(pos)+1)/2
        auc = float(u / (len(pos)*len(neg)))
    return dict(queries=len(rows),positive_pairs=len(pos),negative_pairs=len(neg),auroc=auc,
                separation_margin_mean_cosine=float(np.mean(pos)-np.mean(neg)) if pos and neg else None,
                recall_at_1=sum(r['rank']<=1 for r in rows)/len(rows) if rows else None,
                recall_at_5=sum(r['rank']<=5 for r in rows)/len(rows) if rows else None,rows=rows)


@torch.inference_mode()
def evaluate(args):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    gpu = args.device == 'cuda'
    if not gpu and (os.getenv('CUDA_VISIBLE_DEVICES') != '' or torch.cuda.is_initialized()):
        raise RuntimeError('CPU preflight requires CUDA_VISIBLE_DEVICES empty and CUDA uninitialized')
    if gpu and 'SLURM_JOB_ID' not in os.environ:
        raise RuntimeError('GPU execution requires a Slurm allocation')
    packet = Packet(args.data)
    m = packet.manifest
    regimes = dict(near_medium=m['eval_pairs_near_medium'],wide_baseline=m['eval_pairs_wide_baseline'])
    fit = m['pca_fit_frames']
    negatives = m['hard_negatives']
    if args.smoke:
        regimes = {k:v[:1] for k,v in regimes.items()}
        fit = [k for k in fit if 'cache' in packet.frames[k]] + [k for k in fit if 'cache' not in packet.frames[k]][:2]
    pairs = regimes['near_medium'] + regimes['wide_baseline']
    eval_ids = sorted({r[k] for r in pairs+negatives for k in ('a','b')})
    if set(fit) & set(eval_ids):
        raise ValueError('PCA/evaluation overlap')
    names = sorted(set(fit+eval_ids))
    assert args.smoke or set(names)==set(packet.frames)
    dino = load_model(args.dino).to(args.device)
    salad = load_model(args.salad, salad=True).to(args.device)
    last, last4, ling = {}, {}, {}
    global_keys = {k:{} for k in ('dinov2_gem_768','dinov2_quad4_3072','dino_salad','lingbot_quad4_8192')}
    timings = []
    peak = []
    for name in names:
        rgb = packet.rgb(name)
        image = torch.from_numpy(rgb).permute(2,0,1).to(args.device)
        if gpu:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
        tick = time.perf_counter()
        features = dino.extract_features(image)
        if gpu:
            end.record()
            end.synchronize()
            timings.append(start.elapsed_time(end))
            peak.append(torch.cuda.max_memory_allocated())
        else:
            timings.append(1000*(time.perf_counter()-tick))
        last[name] = finite(features['patch_last']).cpu()
        if name in eval_ids:
            last4[name] = finite(features['patch_last4']).cpu()
        for method, key in [('dinov2_gem_768','gem_global'),('dinov2_quad4_3072','quad4')]:
            global_keys[method][name] = finite(features[key]).cpu()
        square = torch.from_numpy(cv2.resize(rgb,(336,336))).permute(2,0,1).to(args.device)
        global_keys['dino_salad'][name] = finite(salad(square)).cpu()
        if cache := packet.frames[name].get('cache'):
            with packet.arrays(cache) as f:
                if name in fit:
                    x = torch.from_numpy(f['patches']).float()
                else:
                    tokens = torch.from_numpy(f['tokens']).float()
                    x = tokens[-1,-432:]
                    q = tokens[0,-432:].reshape(2,9,2,12,-1).mean((1,3)).flatten()
                    global_keys['lingbot_quad4_8192'][name] = unit(q)
                ling[name] = unit(x.reshape(18,24,2048))
    fit_ling = [k for k in fit if k in ling]
    eval_ling = [k for k in eval_ids if k in ling]
    pcas = dict(dino=fit_pca(last,fit,args.device),lingbot=fit_pca(ling,fit_ling,args.device))
    summary = dict(schema=1,smoke=args.smoke,device=args.device,torch_version=str(torch.__version__),
                   gpu=torch.cuda.get_device_name() if gpu else None,fit_frames=fit,lingbot_fit_frames=fit_ling,
                   spectrum=dict(dino=spectrum(last,eval_ids,pcas['dino']),
                                 lingbot=spectrum(ling,eval_ling,pcas['lingbot'])),
                   extraction=dict(frames=names,ms_per_frame=timings,mean_ms=float(np.mean(timings)),
                       p50_ms=float(np.median(timings)),peak_allocated_bytes=max(peak) if peak else None,
                       timing='DINO features only, resident RGB; both model weights resident, includes first call'),
                   protocol=dict(precision='all MNNs; nearest visible B LiDAR hit within 4px and 3D tolerance; unsupported count as misses',
                       pnp='A LiDAR points to full B RGB grid; EPNP RANSAC 4px/1000/.999; LM after LK',
                       errors='camera-center and geodesic errors on returned poses; all pairs in success denominators',
                       retrieval='labeled galleries; one positive plus all verified distractors; AUROC uses separate hard-negative pairs',
                       lingbot='last cached layer for localization and PCA; original layer 0 raw means for quadrant retrieval'))
    results = []
    for regime, items in regimes.items():
        for pair in items:
            a,b = pair['a'],pair['b']
            with packet.arrays(f'hits/{a}.npz') as f:
                ha = dict(f)
            with packet.arrays(f'hits/{b}.npz') as f:
                hb = dict(f)
            src,cells = source_points(ha,24)
            ta,tb = (np.array(packet.frames[k]['T_world_cam']) for k in (a,b))
            gt = np.linalg.inv(tb) @ ta
            tree = cKDTree(hb['uv'])
            record = dict(a=a,b=b,regime=regime,geometry=pair,methods={})
            def compare(name, x, y, fine=False):
                ids, xy = matches(x,y,src,cells)
                if fine:
                    ga,gb = [cv2.cvtColor(packet.rgb(k),cv2.COLOR_RGB2GRAY) for k in (a,b)]
                    mask,xy = refine_lk(ga,gb,ha['uv'][ids],xy)
                    ids = ids[mask]
                record['methods'][name] = score(ids,xy,ha,hb,tree,packet.K,gt,fine)
            for family, maps, dims in [('dino',last,(256,128,64)),('lingbot',ling,(256,128))]:
                if a not in maps or b not in maps:
                    continue
                x,y = (maps[k].to(args.device) for k in (a,b))
                if family == 'dino':
                    compare('dinov2_b14_last_768',x,y)
                    compare('dinov2_b14_last4_768',last4[a].to(args.device),last4[b].to(args.device))
                    compare('dinov2_b14_plus_fine_rgb',x,y,True)
                    prefix = 'dinov2_b14'
                else:
                    compare('cached_lingbot_2048',x,y)
                    prefix = 'cached_lingbot'
                for dim in dims:
                    for white in ([False,True] if family=='dino' else [False]):
                        compare(f'{prefix}_pca{dim}'+('_whitened' if white else ''),
                                project(x,pcas[family],dim,white),project(y,pcas[family],dim,white))
            results.append(record)
    def group(rows):
        methods = sorted({k for r in rows for k in r['methods']})
        return {k:aggregate([r['methods'][k] for r in rows if k in r['methods']]) for k in methods}
    summary['localization'] = {regime:group([r for r in results if r['regime']==regime]) for regime in regimes}
    summary['localization']['36_to_300'] = group([r for r in results if (r['a'],r['b'])==('cam0_0036','cam0_0300')])
    summary['localization']['paired_cache_subset'] = group([r for r in results if 'cached_lingbot_2048' in r['methods']])
    summary['retrieval'] = {scope:{method:retrieval(keys,pairs,negatives,m['retrieval_distractors'],set(keys)&allowed)
                            for method,keys in global_keys.items() if scope=='cache_matched' or method!='lingbot_quad4_8192'}
                            for scope,allowed in [('all',set(eval_ids)),('cache_matched',set(eval_ling))]}
    summary['cuda_initialized'] = torch.cuda.is_initialized()
    assert summary['cuda_initialized'] == gpu
    args.out.mkdir(exist_ok=True,parents=True)
    for name, data in [('gate1a_pairs',dict(schema=1,smoke=args.smoke,pairs=results)),('gate1a_summary',summary)]:
        (args.out/(name+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    np.savez(args.out/'gate1a_pca.npz',**{f'{family}_{field}':tensor.cpu().numpy() for family,pca in pcas.items()
                for field,tensor in zip(('mean','axes','eigenvalues'),pca)})
    packet.tar.close()
    print(json.dumps(dict(smoke=args.smoke,device=args.device,frames=len(names),pairs=len(results),
                          mean_ms=summary['extraction']['mean_ms'],cuda_initialized=summary['cuda_initialized'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for k in ('data','dino','salad','out'):
        parser.add_argument('--'+k, type=Path, required=True)
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--device',choices=('cuda','cpu'),required=True)
    evaluate(parser.parse_args())
