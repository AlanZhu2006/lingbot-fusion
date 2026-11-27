"""CPU-only checks on the sealed source and packet before transfer."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch

assert os.environ['CUDA_VISIBLE_DEVICES']=='' and not torch.cuda.is_initialized()
from abot_recon.model import build_model
from abot_recon.modeling.streaming.network import ABotReconNetwork
from pi3.models.pi3x import Pi3X
from metrics import calibrated, cast, stats, trajectory
from PIL import Image

root=Path(sys.argv[1])
with tarfile.open(root/'oq01_m0_data.tar') as tar:
    m=json.load(tar.extractfile('manifest.json'))
    assert len(m['cam0'])==352 and len(m['windows'])==15
    rays=inside=0
    for n,row in m['frames'].items():
        assert row['scan_end']<=row['timestamp']
        assert Image.open(tar.extractfile(f'rgb/{n}.jpg')).size==(504,280)
        with np.load(io.BytesIO(tar.extractfile(f'obs/{n}.npz').read())) as a:
            for rings in (8,16):
                assert len(a[f'idx{rings}'])==len(a[f'z{rings}'])>0
                assert (a[f'z{rings}']>0).all()
    for w in m['windows']:
        with np.load(io.BytesIO(tar.extractfile("score/"+w['id']+".npz").read())) as a:
            assert len(np.unique(a['ids']))==512 and (a['ring']%4!=0).all()
            if w['split']=='evaluation':
                rays+=512
                inside+=a['frustum'].sum()
    assert (rays,inside)==(6656,1104)
    truth=np.array([m['frames'][n]['T_world_cam'] for n in m['cam0']])
    t=trajectory(truth,truth)
    assert max(t['rigid_ate_m'],t['sim3_ate_m'],t['end_m'],t['rpe50']['m'])<1e-9
xyz=calibrated(np.full((6,8,3),4.),np.array([[2,0,3],[0,2,2],[0,0,1]]))
o=np.array([[.1,.2,0],[50,0,0.]])
d=np.array([[0.,0,1],[0,0,1.]])
r=cast(xyz,o,d)
assert abs(r[0]-4)<1e-8 and np.isnan(r[1])
assert stats(r,np.array([4,4]),o[:,2],d[:,2])['capped_cm']==50
assert not torch.cuda.is_initialized()
print(json.dumps(dict(eval_rays=rays,frustum=int(inside),unique_frames=len(m['frames']),cam0=len(truth),
  tls_camera_polyline_m=t['length_m'],cuda_initialized=False,packet_sha256=hashlib.sha256((root/'oq01_m0_data.tar').read_bytes()).hexdigest())))
