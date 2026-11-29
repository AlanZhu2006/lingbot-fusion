"""Only the evaluator opens score members and target raw spins, after chart commitment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import resource
import struct
import tarfile
import time
import numpy as np
from .chart import Chart, cast
from .common import M0, OUT, RAW, RINGS, Poses, get_packets, save_json, transform

def physical_firings(reader,index,offsets,spin,score):
    reader.seek(int(offsets[spin]))
    t,n = struct.unpack('<dI',reader.read(12))
    assert (t,n)==(index[spin,0],index[spin,2])
    raw = np.frombuffer(reader.read(n*24),dtype='<f4').reshape(n,6)
    rho = np.linalg.norm(raw[:,:3],axis=1)
    pool = np.flatnonzero((raw[:,5]%4!=0) & (rho>.7) & (rho<30.))
    ids = pool[score['ids']]
    assert len(np.unique(ids))==len(ids)==512
    fired = t+raw[ids,4].astype(float)
    np.testing.assert_array_equal(fired, score['return_time'])
    np.testing.assert_array_equal(raw[ids,5],score['ring'])
    np.testing.assert_array_equal(rho[ids],score['reference'])
    return ids,fired,raw[ids,:3].astype(float)

def score_block(task):
    split,p,query,s,ids,firing,raw = task
    folder = OUT/split/p['id']
    start = time.monotonic()
    result = dict(firing_ids=ids,reference=s['reference'],frustum=s['frustum'],
                  firing_time=firing,physical_ring=s['ring'])
    for rings in RINGS:
        poses = Poses(rings)
        with np.load(folder/f'chart_{rings}.npz') as arrays:
            chart = Chart(dict(arrays))
        world_local = np.linalg.inv(chart.anchor)
        cam = world_local @ poses.camera(p,query['time'])
        primary = transform(s['origin'],cam),s['direction'] @ cam[:3,:3].T
        o,d,_ = poses.rays(query['spin'],firing,raw,query['time'])
        sensitive = transform(o,world_local),d @ world_local[:3,:3].T
        for name,(o,d) in [('tls',primary),('d2',sensitive)]:
            np.testing.assert_allclose(np.linalg.norm(d,axis=1),1,atol=1e-6,rtol=0)
            pred,opp = cast(chart,o,d)
            result[f'{name}_{rings}'] = pred
            result[f'{name}_{rings}_competing'] = opp
            assert ((pred[np.isfinite(pred)] >= .7) & (pred[np.isfinite(pred)] <= 30)).all()
    np.savez(folder/'scores.npz',**result)
    save_json(folder/'evaluation_runtime.json',dict(seconds=time.monotonic()-start,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    print('scored once',p['id'],flush=True)

def evaluate(split, workers):
    base=OUT/split
    packets=get_packets(split)
    queries=json.loads((base/'queries.json').read_text())
    for p in packets:
        for rings in RINGS:
            folder=base/p['id']
            receipt=json.loads((folder/f'commit_{rings}.json').read_text())
            assert hashlib.sha256((folder/f'chart_{rings}.npz').read_bytes()).hexdigest()==receipt['sha256']
    index=np.loadtxt(RAW/'input/scan_index.txt')
    offsets=np.r_[0,np.cumsum(12+24*index[:,2].astype('i8'))]
    with (base/'opened.json').open('x') as log:
        json.dump(dict(blocks=[p['id'] for p in packets],chart_hashes_verified=True,time_unix=time.time()),log)
    todo=[]
    with tarfile.open(M0) as archive,(RAW/'input/spins.bin').open('rb') as reader:
        for p in packets:
            q=queries[p['id']]
            assert min(q['spin']-np.array(p['spins']))>0 and p['cutoff']<q['time']
            with np.load(io.BytesIO(archive.extractfile(f"score/{p['id']}.npz").read())) as f:
                s={k:f[k] for k in ('ids','origin','direction','reference','frustum','ring','return_time')}
            ids,firing,raw=physical_firings(reader,index,offsets,q['spin'],s)
            todo.append((split,p,q,s,ids,firing,raw))
    if split=='evaluation':
        assert (sum(len(t[4]) for t in todo),sum(t[3]['frustum'].sum() for t in todo))==(6656,1104)
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(score_block,todo))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split')
    parser.add_argument('--workers',type=int,default=3,choices=range(1,5))
    args=parser.parse_args()
    evaluate(args.split,args.workers)
