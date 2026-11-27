"""Build the paired M0 packet on CPU. Run with python -B -m token_field.m0.pack_m0."""
import hashlib
import io
import json
import os
import tarfile
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from token_field.gate1a_pack import ROOT, Route, transform
from token_field.gate1b0_pack import Spins, add
from token_field.gate1b0_eval import RayProfile, mls, take

OUT = ROOT / 'runs/token-field-gate-m0'
ARCHIVE = ROOT / 'runs/token-field-gate1b0-final/oq01_gate1b0_data.tar'
K = np.array([[252., 0, 251.5], [0, 252., 139.5], [0, 0, 1.]])
SIZE = (504, 280)


def npz(**data):
    buf = io.BytesIO()
    np.savez_compressed(buf, **data)
    return buf.getvalue()


def sparse(raw, extrinsic, stride):
    rings = raw[:, 5].astype(int)
    r = np.linalg.norm(raw[:, :3], axis=1)
    xyz = transform(raw[(rings % stride == 0) & (r > .7) & (r < 30), :3], extrinsic)
    xyz = xyz[xyz[:, 2] > .5]
    uv = np.rint((xyz @ K.T)[:, :2] / xyz[:, 2:]).astype(int)
    ok = ((uv >= 0) & (uv < SIZE)).all(1)
    flat = uv[ok, 1] * SIZE[0] + uv[ok, 0]
    z = xyz[ok, 2].astype('f4')
    order = np.argsort(z, kind='stable')
    idx, first = np.unique(flat[order], return_index=True)
    assert len(idx)
    return idx.astype('i4'), z[order[first]]


def targets(tar, original, w):
    def read(path):
        return np.load(io.BytesIO(tar.extractfile(path).read()))
    i = w['scans'][-1]
    pose = np.linalg.inv(original['frames'][w['id']]['T_world_cam'])
    with read(f'scoring/{i}.npz') as f:
        ids = take(f['ring'], 512, 710+i)
        assert (f['ring'][ids] % 4 != 0).all()
        raw = f['raw'][ids]
        ref = np.linalg.norm(raw, axis=1)
        o = transform(f['origin'][ids], pose).astype('f4')
        d = (((f['world'][ids]-f['origin'][ids]) @ pose[:3, :3].T) / ref[:, None]).astype('f4')
        arrays = dict(ids=ids, origin=o, direction=d, reference=ref, ring=f['ring'][ids],
                      return_time=f['start']+f['offset'][ids].astype('f8'))
    xyz = o + ref[:, None]*d
    uv = (xyz @ K.T)[:, :2] / xyz[:, 2:]
    arrays['frustum'] = (xyz[:, 2] > 0) & ((uv >= 0) & (uv <= np.array(SIZE)-1)).all(1)
    observed = {4:[], 8:[]}
    for sid in w['scans']:
        with read(f'scans/{sid}.npz') as f:
            for stride in observed:
                keep = f['ring'] % stride == 0
                observed[stride].append(transform(f['world'][keep], pose))
                if sid == i:
                    points = f['raw'][keep].astype('f8')
                    radii = np.linalg.norm(points, axis=1)
                    _, nn = cKDTree(points/radii[:, None]).query(raw.astype('f8')/np.linalg.norm(raw.astype('f8'),axis=1)[:, None])
                    arrays[f'angular{64//stride}'] = radii[nn]
    for stride, blocks in observed.items():
        points = np.concatenate(blocks)
        decoder, chart = mls(points[np.linalg.norm(points, axis=1) < 32], torch.tensor(K).float())
        t, ok = RayProfile(chart, torch.from_numpy(o), torch.from_numpy(d)).trace(chart, decoder)
        arrays[f'b7_{64//stride}'] = np.where(ok.numpy(), t.numpy(), np.nan)
    return arrays


def pack():
    assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    assert hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() == '01fb93250e48179140d3c558a56c6357f2fda4aa3384a6c94d780057999f3cb5'
    route = Route()
    spins = Spins(route)
    assert np.all(np.diff(spins.index[:, 1]) > 0)
    cam0 = [f'cam0_{i:04d}' for i in range(route.times.shape[1])]
    assert len(cam0) == 352
    maps = [cv2.fisheye.initUndistortRectifyMap(np.array(c['camera_matrix']['data']).reshape(3,3),
            np.array(c['distortion_coefficients']['data']), np.eye(3), K, SIZE, cv2.CV_32FC1) for c in route.intr]
    target = OUT/'oq01_m0_data.tar'
    tmp = target.with_suffix('.tmp')
    with tarfile.open(ARCHIVE) as src, tarfile.open(tmp, 'w') as dst, torch.inference_mode():
        old = json.load(src.extractfile('manifest.json'))
        ws = old['windows']
        assert [w['split'] for w in ws] == ['development']*2 + ['evaluation']*13
        meta = dict(K=K.tolist(), size=SIZE, crop='native fisheye 1440x1080 -> rectified 504x378; center crop 49 rows each edge, single remap; JPEG quality 95',
                    windows=ws, cam0=cam0, frames={}, calibration=route.cal,
                    conditioning='most recent complete raw spin, fixed T_cam_lidar, no motion deskew; nearest pixel, nearest axial depth')
        for name in sorted(set(cam0).union(n for w in ws for n in w['frames'])):
            c, i = int(name[3]), int(name[5:])
            exposure = route.times[c, i]
            scan = int(np.searchsorted(spins.index[:, 1], exposure, side='right')-1)
            assert scan >= 0
            start, end = spins.index[scan, :2]
            raw = spins.read(scan)
            assert end <= exposure and start + raw[:, 4].astype('f8').max() <= exposure
            if name in old['frames']:
                assert old['frames'][name]['timestamp'] == exposure
                np.testing.assert_allclose(route.wc[c, i], old['frames'][name]['T_world_cam'], rtol=0, atol=1e-12)
                route.wc[c, i] = old['frames'][name]['T_world_cam']
            extr = np.asarray(route.cal[f'cam{c}']['T_cam_lidar'])
            native = cv2.imread(str(route.files[c][i]))
            assert native.shape[:2] == (1080,1440)
            ok, jpg = cv2.imencode('.jpg', cv2.remap(native, *maps[c], cv2.INTER_LINEAR), [cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            add(dst, f'rgb/{name}.jpg', jpg.tobytes())
            obs = {}
            for rings in (16,8):
                obs[f'idx{rings}'], obs[f'z{rings}'] = sparse(raw, extr, 64//rings)
            add(dst, f'obs/{name}.npz', npz(**obs))
            meta['frames'][name] = dict(timestamp=exposure, native=route.files[c][i].name,
                    scan=scan, scan_end=end, T_world_cam=route.wc[c, i].tolist())
        # Common exposure and rig for camera-rate FAST-LIO comparisons.
        times = route.times[0]
        for rings in (64,16,8):
            rows = np.loadtxt(ROOT/f'runs/token-field-gate1b-001/ring{rings:02d}/poses.txt')
            assert rows[0,0] <= times[0] < times[-1] <= rows[-1,0]
            T = np.tile(np.eye(4), (len(times),1,1))
            T[:,:3,:3] = Slerp(rows[:,0],Rotation.from_quat(rows[:,4:8]))(times).as_matrix()
            T[:,:3,3] = np.stack([np.interp(times, rows[:,0], x) for x in rows[:,1:4].T],1)
            add(dst, f'score/fast{rings}.npz', npz(poses=T @ np.linalg.inv(route.cal['cam0']['T_cam_lidar'])))
        total = inside = 0
        err = {k:[] for k in ('b7_16','b7_8','angular16','angular8')}
        for w in ws:
            assert meta['frames'][w['id']]['scan'] == w['scans'][-1]
            a = targets(src, old, w)
            add(dst, f"score/{w['id']}.npz", npz(**a))
            if w['split'] == 'evaluation':
                total += len(a['ids'])
                inside += int(a['frustum'].sum())
                for k in err:
                    err[k].extend(np.minimum(1,np.nan_to_num(abs(a[k]-a['reference']),nan=1)))
            print('packed',w['id'],flush=True)
        means = {k:float(np.mean(v)*100) for k,v in err.items()}
        assert total == 6656 and 1000 < inside < 1356
        np.testing.assert_allclose([means[k] for k in ('b7_16','angular16','angular8')], [32.52,30.70,38.93], atol=.025)
        meta.update(eval_rays=total, frustum_rays=inside, control_cm=means)
        add(dst,'manifest.json',json.dumps(meta,allow_nan=False).encode())
    assert not torch.cuda.is_initialized()
    tmp.replace(target)
    print(total,inside,means,target.stat().st_size,'cuda_initialized=False')


if __name__ == '__main__':
    pack()
