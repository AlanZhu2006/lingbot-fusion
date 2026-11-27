"""Optional real-scan fork. Oxford scan ranges are sensor references, not exact
analytic GT. This single geometry-only transfer diagnostic is outside the gate CI.
"""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import torch
from .episodes import Scan, encode_patch, normalize
from .oq01 import measurement_normals, scan_triplet
from .phase1 import ARMS


def evaluate_oq01(root, model, device):
    import cv2
    scans, origins, ids, anchor = scan_triplet(root)
    path = root/'runs/late-loop/events/c302_b217_a036/input.npz'
    with np.load(path) as f:
        images, poses, K = f['rgb'], np.linalg.inv(anchor) @ f['poses'], f['K']
    rng = np.random.default_rng(710)
    def tensor(x):
        x = np.asarray(x)
        dtype = {'f':torch.float32, 'i':torch.long, 'b':torch.bool}[x.dtype.kind]
        return torch.as_tensor(x, device=device, dtype=dtype)
    def packet(i, frame):
        T = poses[frame]
        p = scans[i]
        cam = (p-T[:3,3]) @ T[:3,:3]
        q = cam @ K.T
        uv = q[:,:2]/np.where(abs(q[:,2:])>1.e-10,q[:,2:],1.)
        norm, _, reliable = measurement_normals(p,origins[i])
        h,w = images[frame].shape[:2]
        ok = reliable & (cam[:,2]>.5) & (uv>[3,3]).all(1) & (uv<[w-4,h-4]).all(1)
        ix = rng.permutation(np.flatnonzero(ok))[:2400 if i==0 else 1500]
        if len(ix)<12:
            raise ValueError('Too few visible Oxford LiDAR returns')
        p, uv = p[ix], uv[ix]
        u,v = uv.round().astype(int).T
        colors = [images[frame,v+dv,u+du]/255. for du,dv in
                  [(0,0),(-2,0),(2,0),(0,-2),(0,2)]]
        rgb, desc, feat = encode_patch(colors)
        partner = 1 if frame==0 else 3
        def gray(j):
            return cv2.cvtColor(images[j],cv2.COLOR_RGB2GRAY)
        uv2, valid, _ = cv2.calcOpticalFlowPyrLK(gray(frame),gray(partner),
                                                 uv.astype('f4')[:,None], None)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(gray(partner),gray(frame),uv2,None)
        keep = valid.ravel().astype(bool) & back_ok.ravel().astype(bool)
        keep &= np.linalg.norm(back[:,0]-uv,axis=1)<1.
        return Scan(*map(tensor,(p,norm[ix],rgb,desc,feat,normalize(p-T[:3,3]),uv,
                                 uv2[:,0],keep,T,poses[partner])))
    a,b = packet(0,0),packet(1,4)
    empty = a.points[:0]
    old = replace(a,points=empty,normals=empty,desc=a.desc[:0])
    ep = SimpleNamespace(a=a,b=b,old=old,K=tensor(K),rings_a=(empty,empty),
                         rings_b=(empty,empty),permutation=tensor(rng.permutation(len(b.points))))
    fork = model.prepare(ep)
    o,d,_,_,T,intrinsics,uv = fork.evidence.reprojection
    # Bracket B's measured range locally for stereo TTT, independent of C.
    dist = (b.points[b.stereo_ok][::18]-o).norm(dim=1)
    fork.evidence = replace(fork.evidence,reprojection=(o,d,(dist-.2).clamp_min(.1),dist+.2,T,intrinsics,uv))
    p = scans[2]
    n,_,ok = measurement_normals(p,origins[2])
    ix = rng.choice(len(p),256,replace=False)
    d = tensor(normalize(p[ix]-origins[2]))
    o = tensor(origins[2]).expand_as(d)
    truth = tensor(np.linalg.norm(p[ix]-origins[2],axis=1))
    results = {}
    for arm in ARMS:
        chart = model.commit(fork,ep,arm)
        chunks = [model.decoder.ray_first_hit(chart,oo,dd,.7,45.,887)
                  for oo,dd in zip(o.split(8),d.split(8))]
        t,hit = map(torch.cat,zip(*chunks))
        err = 100*(t[hit]-truth[hit]).abs()
        keep = hit & tensor(ok[ix])
        normals = model.decoder(chart,o[keep]+t[keep,None]*d[keep]).normal
        angle = (normals*tensor(n[ix])[keep]).sum(1).clamp(-1,1).acos().rad2deg()
        results[arm] = dict(hits=int(hit.sum()),coverage_pct=float(hit.float().mean()*100),
                            range_mae_cm=float(err.mean()) if len(err) else None,
                            range_median_cm=float(err.quantile(.5)) if len(err) else None,
                            normal_deg=float(angle.mean()) if len(angle) else None)
    return dict(scan_ids=ids.tolist(), rays=len(d), arms=results,
                reference='deskewed scan; no analytic pose or unrelated-place truth')
