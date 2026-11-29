"""Separate evaluator. Verify the complete prediction freeze before opening either reference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from token_field.oq02.local import ROOT, STAGE, OUT, clock
from token_field.oq02.stage import SEQ
from token_field.stage0_implicit.oq01_io import load_oq01_calib
from token_field.stage0_lingbot_v2.math_utils import trajectory_metrics
from token_field.stage3_loop.integrity import D2
from token_field.stage3_loop.s32_pgo import invT

RINGS=(64,16,8,4,0)
SEAL=Path('/home/asus/Research/codex_out/oq02_preregistration.md')
SEAL_SHA='deb461f9cfc38c1f6cd3e344e5436e9a71ee7fe950dfbac033ec5a6c064d0d0d'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''): h.update(block)
    return h.hexdigest()


def freeze():
    files=[OUT/'artifacts'/f'oq02_A{a}.npz' for a in (1,8)]
    for r in RINGS:
        files += [OUT/f'd2/{r}r.npz',OUT/f'p2/{r}r.npz',OUT/f'p2/{r}r.queries.json',OUT/f'p2/{r}r.graph.json']
        if r: files.append(OUT/f'fastlio/ring{r:02}/poses.txt')
    assert all(p.is_file() and p.stat().st_size for p in files)
    with (OUT/'predictions.sha256').open('x') as f:
        for p in files:
            p.chmod(p.stat().st_mode & ~0o222)
            f.write(f'{sha(p)}  {p.relative_to(OUT)}\n')
    (OUT/'predictions.sha256').chmod(0o444)


def poses_at(rows,t):
    assert rows[0,0]<=t[0]<=t[-1]<=rows[-1,0] and np.all(np.diff(rows[:,0])>0)
    T=np.tile(np.eye(4),(len(t),1,1))
    T[:,:3,:3]=Slerp(rows[:,0],Rotation.from_quat(rows[:,4:8]))(t).as_matrix()
    T[:,:3,3]=np.stack([np.interp(t,rows[:,0],v) for v in rows[:,1:4].T],1)
    return T


def reference(path,t):
    rows=np.loadtxt(path)
    _,idx=np.unique(rows[:,0],return_index=True)
    rows=rows[idx]
    # GT validity is an evaluator property. Missing GT is counted and never
    # replaced with extrapolated labels.
    valid=(t>=rows[0,0])&(t<=rows[-1,0])
    T=np.full((len(t),4,4),np.nan)
    rig=load_oq01_calib(STAGE)
    T[valid]=poses_at(rows,t[valid])@rig['T_bl']@invT(rig['T_cl'])
    return T,valid


def metric(P,G):
    d=trajectory_metrics(P,G)
    return dict(rigid_ate_m=d['rigid_ate_m'],rpe10=d['rpe10'])


def quarters(P,G,distance):
    a=P[:,:3,3]-P[:,:3,3].mean(0)
    b=G[:,:3,3]-G[:,:3,3].mean(0)
    u,_,v=np.linalg.svd(a.T@b)
    R=(u*np.array([1,1,np.linalg.det(u@v)]))@v
    error=np.sum((a@R-b)**2,axis=1)
    bins=np.minimum((distance/distance[-1]*4).astype(int),3)
    return [float(np.sqrt(error[bins==k].mean())) for k in range(4)]


def score():
    subprocess.run(['sha256sum','--strict','--quiet','-c','predictions.sha256'],cwd=OUT,check=True)
    assert sha(SEAL)==SEAL_SHA
    _,t=clock()
    gt,valid=reference(SEQ/'processed/trajectory/gt-tum.txt',t)
    with np.load(D2/'oq01_A1_64r.npz') as z: prevt=z['t']
    prior,prior_valid=reference(ROOT/'runs/long-oxford/raw/gt-tum.txt',prevt)
    G=gt[valid]
    dist=np.r_[0.,np.linalg.norm(np.diff(G[:,:3,3],axis=0),axis=1).cumsum()]
    p1={}; p2={}
    for r in RINGS:
        with np.load(OUT/f'd2/{r}r.npz') as z:
            assert np.array_equal(t,z['t'])
            orig=z['map'][valid]
            row=dict(live=metric(z['live'][valid],G),map=metric(orig,G),fastlio=None)
        if r:
            poses=np.loadtxt(OUT/f'fastlio/ring{r:02}/poses.txt')
            row['fastlio']=metric(poses_at(poses,t) [valid] @invT(load_oq01_calib(STAGE)['T_cl']),G)
        p1[r]=row
        with np.load(OUT/f'p2/{r}r.npz') as z:
            assert np.array_equal(z['t'],t)
            P=z['map'][valid]
            metrics=metric(P,G)
            metrics.update(quarter_rmse_m=quarters(P,G,dist),d2_quarter_rmse_m=quarters(orig,G,dist))
        queries=json.loads((OUT/f'p2/{r}r.queries.json').read_text())
        edges=[]
        for query in queries:
            e=query['winner']
            if e is None or not e['accepted']: continue
            i,q=e['old'],e['query']
            cross=e['route']=='oq01'
            ok=bool(valid[q] and (prior_valid if cross else valid)[i])
            err=None
            if ok:
                expected=invT((prior if cross else gt)[i])@gt[q]
                delta=invT(expected)@e['T']
                m=float(np.linalg.norm(delta[:3,3]))
                deg=float(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude()))
                err=dict(m=m,deg=deg,false=(m>1 or deg>5))
            edges.append(dict(source=e['route'],old=i,query=q,error=err,inliers=e['inliers'],chi2=e['statistic'],dof=e['dof']))
        false=sum(e['error'] is not None and e['error']['false'] for e in edges)
        unscored=sum(e['error'] is None for e in edges)
        metrics.update(accepted=len(edges),false=false,unscored=unscored,edges=edges,
                       no_winner=sum(row['winner'] is None for row in queries),
                       unidentifiable_winner=sum(row['winner'] is not None and 'failure' in row['winner'] for row in queries),
                       chi2_rejected=sum(row['winner'] is not None and 'cutoff' in row['winner'] and not row['winner']['accepted'] for row in queries),
                       candidate_pairs=sum(row['within']+row['cross'] for row in queries),
                       ate_falls=metrics['rigid_ate_m']<row['map']['rigid_ate_m'],
                       rpe10_ratio={unit:metrics['rpe10'][unit]/row['map']['rpe10'][unit] for unit in ('m','deg')})
        p2[r]=metrics
    wins={r:p1[r]['live']['rigid_ate_m']<p1[r]['fastlio']['rigid_ate_m'] for r in (8,4)}
    better=sum(x['ate_falls'] for x in p2.values())
    ratios={unit:all(x['rpe10_ratio'][unit]<=1.1 for x in p2.values()) for unit in ('m','deg')}
    false=sum(x['false'] for x in p2.values())
    unknown=sum(x['unscored'] for x in p2.values())
    adopt=better>=4 and all(ratios.values()) and false==0 and unknown==0
    report=dict(preregistration_sha256=SEAL_SHA,prediction_manifest_sha256=sha(OUT/'predictions.sha256'),
                frames=len(t),gt_supported_frames=int(valid.sum()),length_m=float(dist[-1]),p1=p1,p2=p2,
                p1_wins=wins,p1_generalises=all(wins.values()),p2_ate_improved_cases=better,
                p2_rpe10_within_ten_percent=ratios,false_edge_instances=false,unscored_edge_instances=unknown,
                operator3='ADOPT' if adopt else 'HOLD',
                torch_batch_state='FAILED during manifest sync after both exports completed',
                recovery='Both atomically published NPZs verified against original hashes before and after per-file manifest fsync. No rerun.',
                torch_job=json.loads((OUT/'submission_receipt.json').read_text())['job_id'])
    (OUT/'oq02_report.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')
    lines=['# OQ02 held-out evaluation','',
           f"**P1 {'generalises' if all(wins.values()) else 'does not meet the registered criterion'}.** D2 live ATE beat FAST-LIO2 at {sum(wins.values())}/2 sparse settings.",
           f"**P2 {report['operator3']}.** Corrected-map ATE fell in {better}/5 cases. The evaluator identified {false} false accepted edge instances across five rings and {unknown} unscored instances.",
           '',f'{valid.sum()}/{len(t)} published frames had GT coverage over {dist[-1]:.1f} m. Both A1 and A8 were exported. The registered P1 and P2 arms used A1.','',
           '## P1', '', 'Rigid ATE is in metres. RPE10 is translation RMSE in metres and rotation RMSE in degrees over 10 m of reference travel.','',
           '| Rings | D2 live ATE | D2 map ATE | FAST-LIO2 ATE | D2 live RPE10 (m / °) | D2 map RPE10 (m / °) | FAST-LIO2 RPE10 (m / °) |',
           '|---:|---:|---:|---:|---:|---:|---:|']
    def fmt(z):
        return f"{z['rpe10']['m']:.3f} / {z['rpe10']['deg']:.2f}"
    for r,row in p1.items():
        a,b,c=row['live'],row['map'],row['fastlio']
        fa=f"{c['rigid_ate_m']:.3f}" if c else '—'
        lines.append(f"| {r} | {a['rigid_ate_m']:.3f} | {b['rigid_ate_m']:.3f} | {fa} | {fmt(a)} | {fmt(b)} | {fmt(c) if c else '—'} |")
    lines+=['','The 0-ring FAST-LIO2 entry is inapplicable because the frontend requires LiDAR returns. Dense-ring results are descriptive.','',
            '## P2','', 'Each query searched one combined pool. Counts below are within-session / cross-session. Quarter RMSE uses one whole-route rigid alignment and four equal intervals of GT arc length.','',
            '| Rings | D2 → corrected ATE (m) | Corrected RPE10 (m / °) | RPE10 change (m / °) | Quarter RMSE Q1–Q4 (m) | Accepted | False |',
            '|---:|---:|---:|---:|---|---:|---:|']
    for r,x in p2.items():
        counts=[sum(e['source']==s for e in x['edges']) for s in ('oq02','oq01')]
        errors=[sum(e['source']==s and bool(e['error'] and e['error']['false']) for e in x['edges']) for s in ('oq02','oq01')]
        pct=[f"{100*(x['rpe10_ratio'][u]-1):+.1f}%" for u in ('m','deg')]
        q=' / '.join(f'{v:.3f}' for v in x['quarter_rmse_m'])
        lines.append(f"| {r} | {p1[r]['map']['rigid_ate_m']:.3f} → {x['rigid_ate_m']:.3f} | {fmt(x)} | {' / '.join(pct)} | {q} | {counts[0]} / {counts[1]} | {errors[0]} / {errors[1]} |")
    lines+=['','## Registered branches and interpretation','',
            f"- Sparse-ring live-ATE wins were 8r = {wins[8]} and 4r = {wins[4]}.",
            f"- The ≥4/5 map-ATE condition {'passed' if better>=4 else 'failed'}. The ≤10% RPE10-rise condition {'passed' if ratios['m'] else 'failed'} for translation and {'passed' if ratios['deg'] else 'failed'} for rotation. The zero-false-accept condition {'passed' if false==0 and unknown==0 else 'failed'}.",
            '- Every tenth published frame queried all eligible candidates. OQ02 eligibility used D2 map-release time plus 64 published frames. OQ01 supplied every tenth prior keyframe. A tie retained the first maximum in ascending OQ02 frame order followed by ascending OQ01 frame order.',
            '- Per-pair pixel VCE uses the same inliers for variance estimation and testing. RSS divided by the fitted variance equals the degrees of freedom, so the registered 0.99 test cannot reject a valid fitted winner. The held-out GT audit measures the consequence.',
            '- SE(3) fitting uses the same per-edge right Jacobians and Student-t weights as S3-2. The sparse multi-edge assembly agreed with the single-loop reference to within 1e-12 on a synthetic graph.',
            '- Torch finished both exports on job 25037902. Its batch exit was 1 during filesystem-wide checksum-manifest sync. Both archived hashes verified before and after per-file fsync recovery and again after transfer. No inference arm was repeated.',
            '- The first accepted cross-session edge initialized one rigid prior-to-current transform per ring. Subsequent solves preserved all OQ01 internal poses and refined this transform. The graph used S3-2 marginal covariances, robust objective, and rigid live re-anchoring.',
            '- The local packet used only the published filenames, synchronized shutters, scan-clock coverage and M0/M1 camera rectification. Export files retain an all-NaN truth field for schema compatibility. GT was opened only after the complete prediction freeze.',
            '', 'The JSON report lists every accepted frame pair, its GT translation and rotation error, and false-edge status. Counts across ring settings can include repeated physical frame pairs.']
    (OUT/'oq02_summary.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    {'freeze':freeze,'score':score}[sys.argv[1]]()
