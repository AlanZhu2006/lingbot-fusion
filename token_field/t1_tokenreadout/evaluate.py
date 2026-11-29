"""One post-freeze evaluator opening, reusing the T0 charts, nominated IDs and caster."""
from concurrent.futures import ProcessPoolExecutor
import io
import json
import resource
import tarfile
import time
import numpy as np
import torch
from token_field.t0_tokenmap.common import OUT as T0, M0, RAW, Poses
from token_field.t0_tokenmap.chart import cast
from token_field.t0_tokenmap.evaluator import physical_firings
from .common import OUT,SEEDS,ARMS,RINGS,load,save_json,digest,verify_prereg,transform
from .model import MLP
from .read import LearnedChart

def models(freeze):
    torch.set_num_threads(1)
    values=[]
    for seed in SEEDS:
        for arm in ARMS:
            key=f'{seed}_{arm}'
            path=OUT/freeze['selected'][key]
            assert digest(path)==freeze['sha256'][key]
            m=MLP()
            m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
            values.append(m.eval().requires_grad_(False))
    return values

def score(task):
    p,q,s,ids,ts,raw,freeze=task
    nets=models(freeze)
    result=dict(firing_ids=ids,firing_time=ts,ring=s['ring'],frustum=s['frustum'],reference=s['reference'])
    directory=T0/'evaluation'/p['id']
    for r in RINGS:
        with np.load(directory/f'chart_{r}.npz') as f:
            chart=LearnedChart(dict(f),nets)
        pose=Poses(r)
        local=np.linalg.inv(chart.anchor)
        cam=local@pose.camera(p,q['time'])
        tls=(transform(s['origin'],cam),s['direction']@cam[:3,:3].T)
        o,d,_=pose.rays(q['spin'],ts,raw,q['time'])
        d2=(transform(o,local),d@local[:3,:3].T)
        for mode,(origin,dirs) in [('tls',tls),('d2',d2)]:
            np.testing.assert_allclose(np.linalg.norm(dirs,axis=1),1,atol=1e-6,rtol=0)
            preds,_=cast(chart,origin,dirs)
            assert preds.shape==(512,6) and not np.isinf(preds).any()
            assert ((preds[np.isfinite(preds)]>=.7)&(preds[np.isfinite(preds)]<=30)).all()
            result[f'{mode}_{r}']=preds
    np.savez(OUT/'locked_ranges'/(p['id']+'.npz'),**result)
    print('scored once',p['id'],flush=True)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024

def main():
    verify_prereg()
    freeze=load(OUT/'model_freeze.json')
    assert freeze['prereg_sha256']==digest(OUT/'preregistration.md')
    assert freeze['total_training_wall_s']<10800
    models(freeze)
    start=time.time()
    with (OUT/'locked_open.json').open('x') as f:
        json.dump(dict(open_unix=start,freeze_sha256=digest(OUT/'model_freeze.json')),f)
    assert start>freeze['freeze_unix']
    assert digest(T0/'projection.npy')==freeze['projection_sha256']
    packets=load(T0/'evaluation/packets.json')
    queries=load(T0/'evaluation/queries.json')
    hashes={}
    for p in packets:
        q=queries[p['id']]
        assert max(p['spins'])<q['spin'] and p['cutoff']<q['time']
        folder=T0/'evaluation'/p['id']
        for r in RINGS:
            k=f"{p['id']}/{r}"
            hashes[k]=digest(folder/f'chart_{r}.npz')
            assert hashes[k]==load(folder/f'commit_{r}.json')['sha256']
    assert len(hashes)==39
    (OUT/'locked_ranges').mkdir()
    index=np.loadtxt(RAW/'input/scan_index.txt')
    offsets=np.r_[0,np.cumsum(12+24*index[:,2].astype('i8'))]
    tasks=[]
    with tarfile.open(M0) as archive,(RAW/'input/spins.bin').open('rb') as reader:
        for p in packets:
            q=queries[p['id']]
            with np.load(io.BytesIO(archive.extractfile(f"score/{p['id']}.npz").read())) as f:
                s={k:f[k] for k in ('ids','origin','direction','reference','frustum','ring','return_time')}
            ids,ts,raw=physical_firings(reader,index,offsets,q['spin'],s)
            tasks.append((p,q,s,ids,ts,raw,freeze))
    assert (sum(len(t[3]) for t in tasks),sum(t[2]['frustum'].sum() for t in tasks))==(6656,1104)
    with ProcessPoolExecutor(3) as pool:
        rss=list(pool.map(score,tasks))
    save_json(OUT/'locked_receipt.json',dict(blocks=[p['id'] for p in packets],charts=hashes,
         n=6656,frustum_n=1104,elapsed_s=time.time()-start,peak_worker_rss_bytes=max(rss)))
if __name__=='__main__':
    main()
