"""Check packet provenance and invariants independently of comparative scores."""
import argparse
import hashlib
import json
import numpy as np
from token_field.stage0_implicit.oq01_io import OQ01SpinReader
from .common import ARMS, OUT, RINGS, Poses, get_packets, save_json
from .chart import centers
from token_field.stage0_implicit.scalar_field import _pack

def check_sources(split):
    reader = OQ01SpinReader()
    for p in get_packets(split):
        folder = OUT/split/p['id']
        assert not (folder/(p['id']+'.jpg')).exists()
        K = np.array(p['K'])
        ext = np.array(p['T_camj_lidar'])
        for frame,spin,t in zip(p['sources'],p['source_spins'],p['source_times']):
            assert reader.index[spin,1] <= t <= p['cutoff'] and spin <= max(p['spins'])
            # Independent check of each archived source raster against raw physical rings.
            raw = reader.read_spin(spin,r_min=0,r_max=np.inf)
            xyz = raw['pts'].astype('f4')
            rho = np.linalg.norm(xyz,axis=1)
            with np.load(folder/(frame+'_rasters.npz')) as obs:
                for r in RINGS:
                    pts = xyz[(rho>.7)&(rho<30)&(raw['ring']%(64//r)==0)] @ ext[:3,:3].T + ext[:3,3]
                    pts = pts[pts[:,2]>.5]
                    uv = np.rint((pts@K.T)[:,:2]/pts[:,2:]).astype(int)
                    ok = ((uv>=0)&(uv<p['size'])).all(1)
                    uv,z = uv[ok],pts[ok,2].astype('f4')
                    ids = uv[:,1]*p['size'][0]+uv[:,0]
                    order = np.argsort(z,kind='stable')
                    pix,idx=np.unique(ids[order],return_index=True)
                    np.testing.assert_array_equal(pix,obs[f'idx{r}'])
                    np.testing.assert_array_equal(z[order[idx]],obs[f'z{r}'])
                    Poses(r,p['cutoff']).camera(p,t)
    reader.close()

def check(split):
    root=OUT/split
    packets=get_packets(split)
    assert len(packets)==(2 if split=='development' else 13)
    queries=json.loads((root/'queries.json').read_text())
    frames=0
    frustum=0
    max_error=0.
    for p in packets:
        folder=root/p['id']
        q=queries[p['id']]
        assert max(p['spins'])<q['spin']
        assert set(p['sources']).isdisjoint(queries)
        with np.load(folder/'features.npz') as f:
            assert f['projected'].shape==(2,20,36,64)
            assert f['z'].shape==(2,280,504)
            frames+=len(f['projected'])
        with np.load(folder/'scores.npz') as s:
            assert len(s['reference'])==512 and len(np.unique(s['firing_ids']))==512
            assert s['frustum'].dtype==bool
            frustum+=int(s['frustum'].sum())
            for rings in RINGS:
                receipt=json.loads((folder/f'commit_{rings}.json').read_text())
                budget=receipt['budget_bytes']
                assert budget['true']==budget['permuted']==budget['decoded']
                max_error=max(max_error,*receipt['roundtrip_max_px'])
                assert receipt['pose_ring']==min(8,rings)
                with np.load(folder/f'chart_{rings}.npz') as a:
                    for field in ('lidar','depth','token','residual'):
                        key=a[field+'_key']
                        assert (np.diff(key)>0).all()
                        np.testing.assert_array_equal(key,_pack(np.floor(centers(key)/.2).astype('i8')))
                    assert a['token_count'].sum() <= 1440
                    assert a['true'].shape==a['decoded'].shape==(len(a['token_key']),64)
                    np.testing.assert_allclose(a['anchor'],Poses(rings).camera(p,p['source_times'][0]))
                    assert hashlib.sha256((folder/f'chart_{rings}.npz').read_bytes()).hexdigest()==receipt['sha256']
                for mode in ('tls','d2'):
                    values=s[f'{mode}_{rings}']
                    assert values.shape==(512,len(ARMS)) and not np.isinf(values).any()
                    assert s[f'{mode}_{rings}_competing'].shape==(512,)
    if split=='evaluation':
        assert frustum==1104
    assert max_error<1e-8
    save_json(root/'verified.json',dict(blocks=len(packets),frames=frames,rays=len(packets)*512,
        frustum=frustum,max_roundtrip_px=max_error,passed=True,checked=[
          'physical firing identity, time, range, ring in evaluator',
          'all committed chart SHA-256 digests and per-ring anchors',
          'decoded-depth and token budgets exactly equal',
          'full 64/8/4-ring source rasters reproduce physical past spins',
          'primary and sensitivity casts for all six arms',
          'all source frames/spins through B, no target spin',
          'patch-center reprojection and packed lattice key round trip']))
    print('verified',split,frames,'source frames',frustum,'frustum rays')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split')
    p.add_argument('--sources-only',action='store_true')
    a=p.parse_args()
    check_sources(a.split)
    if not a.sources_only:
        check(a.split)
