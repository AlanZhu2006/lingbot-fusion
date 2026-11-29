"""Causal exhaustive retrieval and S3-2 multi-loop correction in a movable chart."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import cv2
import numpy as np
from scipy.stats import chi2
from late_loop.visits import Route
from token_field.stage0_lingbot_v2.math_utils import cover_resize_with_K
from token_field.stage3_loop import pnp
from token_field.stage3_loop.s32_pgo import invT
from token_field.stage3_loop.integrity import D2, RGB
from token_field.oq02.local import ROOT, OUT, freeze_npz
from token_field.oq02.multigraph import solve

RINGS=(64,16,8,4,0)
DEST=OUT/'p2'


class Images(Route):
    def __init__(self):
        self.det=cv2.SIFT_create(nfeatures=1100)
        self.prior=tarfile.open(RGB)
        self.current=tarfile.open(OUT/'bundle/oq02_cam0.tar')
        self.meta=json.load(self.current.extractfile('manifest.json'))
    def image(self,session,i):
        if session=='oq01':
            raw=self.prior.extractfile(f'{i:04d}.png').read()
        else:
            key=self.meta['cam0'][i]
            raw=self.current.extractfile(f'rgb/{key}.jpg').read()
        rgb=cv2.cvtColor(cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
        if session=='oq02':
            rgb=cover_resize_with_K(rgb,np.array(self.meta['K']),(512,288))[0]
        return rgb


def retrieve():
    DEST.mkdir()
    cv2.setNumThreads(1)
    images=Images()
    inputs={}
    for route,folder in [('oq01',ROOT/'runs/stage0-lingbot-v2-h200/artifacts'),('oq02',OUT/'artifacts')]:
        with np.load(folder/f'{route}_A1.npz') as f:
            inputs[route]=(f['depths'],f['Ks'].astype(float))
    scale={}
    for r in RINGS:
        for route,path in [('oq01',D2/f'oq01_A1_{r}r.npz'),('oq02',OUT/f'd2/{r}r.npz')]:
            with np.load(path) as f:
                scale[r,route]=np.exp(f['live_eta'])
                if route=='oq02': t,exits=f['t'],f['map_release_t']
    # The two-image S3-1 solver's internal file adapter supplies precisely these
    # precomputed Route.match pixels, shared across ring cases for this pair.
    class CapturePnP:
        def __getattr__(self,name):
            return getattr(cv2,name)
        def solvePnPRansac(self,*args,**kwargs):
            result=cv2.solvePnPRansac(*args,**kwargs)
            self.count=0 if result[3] is None else len(result[3])
            return result
    capture=CapturePnP()
    pnp.cv2=capture
    pair=SimpleNamespace()
    pnp.PairImages=lambda _:pair
    pnp.tarfile=SimpleNamespace(open=lambda _:nullcontext())
    cross=[('oq01',i) for i in range(0,len(inputs['oq01'][0]),10)]
    audit={r:[] for r in RINGS}
    for q in range(0,len(t),10):
        within=[('oq02',int(i)) for i in np.flatnonzero(exits <= t[q-64])] if q>=64 else []
        cand=within+cross
        best={r:None for r in RINGS}
        counts={r:[] for r in RINGS}
        for route,i in cand:
            uv,old=images.match('oq02',q,route,i)
            pair.match=lambda *args:(uv,old)
            for r in RINGS:
                rec=None
                capture.count=0
                failure=None
                if len(uv)>=17:
                    depth,K=inputs[route]
                    try:
                        pose,_,rec=pnp.measure(depth[i],scale[r,route][i],K[i])
                    except np.linalg.LinAlgError as err:
                        failure=str(err)
                    except ValueError as err:
                        failure=str(err)
                        if str(err) not in ('S3-0 split has insufficient PnP support','Fixed EPNP solve failed','Cannot identify the six-dimensional PnP covariance'):
                            raise
                counts[r].append(capture.count)
                if not capture.count or (best[r] and capture.count<=best[r]['inliers']): continue
                if rec is None:
                    best[r]=dict(route=route,old=i,query=q,inliers=capture.count,accepted=False,failure=failure)
                    continue
                residual=np.array(rec['inlier_residual_px'])
                stat=float(residual@residual/rec['sigma2_px2'])
                cutoff=float(chi2.ppf(.99,rec['dof']))
                convert=np.eye(6)
                convert[3:,3:]=pose[:3,:3].T
                best[r]=dict(route=route,old=i,query=q,inliers=rec['inliers'],dof=rec['dof'],
                             sigma2_px2=rec['sigma2_px2'],statistic=stat,cutoff=cutoff,accepted=stat<=cutoff,
                             T=pose.tolist(),cov=(convert@rec['covariance']@convert.T).tolist())
        for r in RINGS:
            audit[r].append(dict(query=q,within=len(within),cross=len(cross),inliers=counts[r],winner=best[r]))
        print('query',q,'pairs',len(cand),flush=True)
    for r in RINGS:
        (DEST/f'{r}r.queries.json').write_text(json.dumps(audit[r],allow_nan=False)+'\n')


def correct(r):
    with np.load(OUT/f'd2/{r}r.npz') as f:
        raw,base,Z,cov,t=(f[k] for k in ('live','map','odom_Z','odom_cov','t'))
    with np.load(D2/f'oq01_A1_{r}r.npz') as f:
        prior=f['map']
    queries=json.loads((DEST/f'{r}r.queries.json').read_text())
    edges={row['query']:row['winner'] for row in queries if row['winner'] and row['winner']['accepted']}
    history=[]; published=[]; records=[]; active=[]
    Q=np.eye(4)
    B=None
    for q,P in enumerate(raw):
        history.append(Q@P)
        if q in edges:
            edge=edges[q]
            active.append(edge)
            cross=edge['route']=='oq01'
            if cross and B is None:
                B=history[q]@invT(np.array(edge['T']))@invT(prior[edge['old']])
            indices=list(range(q))
            targets=list(range(1,q+1))
            offsets=[np.eye(4) for _ in range(q)]
            for e in active:
                old=e['old']
                fixed=e['route']=='oq01'
                indices.append(q+1 if fixed else old)
                targets.append(e['query'])
                offsets.append(prior[old] if fixed else np.eye(4))
            nodes=np.array(history+([] if B is None else [B]))
            measurements=np.concatenate([Z[:q],np.array([e['T'] for e in active])])
            covariances=np.concatenate([cov[:q],np.array([e['cov'] for e in active])])
            nodes,info=solve(nodes,indices,targets,np.array(offsets),measurements,covariances)
            if B is not None: B=nodes[-1]
            history=list(nodes[:q+1])
            Q=history[-1]@invT(P)
            records.append(dict(query=q,edges=len(active),gn=info,anchor=Q.tolist(),prior_to_current=None if B is None else B.tolist()))
        published.append(history[-1])
    freeze_npz(DEST/f'{r}r.npz',live=published,map=np.array(history) if active else base,t=t)
    (DEST/f'{r}r.graph.json').write_text(json.dumps(records,allow_nan=False)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='retrieve': retrieve()
    else: correct(int(sys.argv[1]))
