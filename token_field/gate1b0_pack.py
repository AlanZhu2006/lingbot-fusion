"""Pack OQ01 native-camera crops and physical-ring observations for Gate 1B-0."""
import argparse
import io
import json
import os
import struct
import tarfile
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .gate1a_pack import DEST as GATE1A, ROOT, RUN, Route, array_bytes, fid, transform

DEST = ROOT / 'runs/token-field-gate1b0-dev'
K = np.array([[336., 0., 335.5], [0., 336., 251.5], [0., 0., 1.]])
SIZE = (672, 504)
SIDECAR = np.dtype([('scan', '<u4'), ('time', '<f8'),
                    *((k, '<f8', 7) for k in ('prior_imu', 'prior_lidar', 'post_imu', 'post_lidar')),
                    *((k, '<f8', (6, 6)) for k in ('P_minus', 'P_plus', 'H_lio')),
                    ('features', '<u4'), ('residual', '<f8'), ('iterations', '<u4'),
                    ('velocity_variances', '<f8', 3), ('linearization_xyzw', '<f8', 4)])


def add(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


class Spins:
    def __init__(self, route):
        self.route = route
        self.index = np.loadtxt(RUN / 'input/scan_index.txt')
        self.offset = np.r_[0, (12 + 24*self.index[:, 2].astype('i8')).cumsum()]
        self.path = RUN / 'input/spins.bin'

    def read(self, i):
        with self.path.open('rb') as stream:
            stream.seek(self.offset[i])
            t, n = struct.unpack('<dI', stream.read(12))
            assert t == self.index[i, 0] and n == self.index[i, 2]
            return np.fromfile(stream, '<f4', n*6).reshape(n, 6)

    def split(self, i):
        p = self.read(i)
        depth = np.linalg.norm(p[:, :3], axis=1)
        p = p[(depth > .7) & (depth < 30)]
        ring = p[:, 5].astype('u1')
        assert np.array_equal(ring, p[:, 5]) and ring.max() < 64
        t = self.index[i, 0] + p[:, 4].astype('f8')
        poses = self.route.world_lidar(t)
        o = poses[:, :3, 3]
        y = o + (poses[:, :3, :3] @ p[:, :3, None]).squeeze(-1)
        def group(mask):
            return dict(world=y[mask], origin=o[mask], raw=p[mask, :3],
                        offset=p[mask, 4], ring=ring[mask])
        return group(ring % 4 == 0), group(ring % 4 != 0)


def windows(route, spins, count):
    if not 1 <= count <= 16:
        raise ValueError('expected 1 through 16 disjoint windows')
    # Farthest-first route positions. Reserve the entire traversed exposure/sweep
    # footprint plus a 4 m buffer on each side, including on repeated traversals.
    positions = route.wc[0, :, :3, 3]
    candidates = list(range(7, len(positions)-3))
    indices = [37]
    while len(indices) < count:
        distance = np.linalg.norm(positions[candidates, None]-positions[indices], axis=-1).min(1)
        i = candidates[int(distance.argmax())]
        if distance.max() < 8:
            raise ValueError('insufficient separated spatial blocks')
        indices.append(i)
    result = []
    footprints = []
    for j, i in enumerate(indices):
        cam = (1, 2, 0)[j % 3]
        keys = [(cam, k) for k in range(i-2, i+1)]
        exposure = route.times[cam, i]
        last = int(np.searchsorted(spins.index[:, 1], exposure, side='right')-1)
        ids = list(range(last-20, last+1, 5))
        path = np.vstack([route.wc[keys[0][0], i-2:i+1, :3, 3],
                          route.world_lidar(spins.index[last-20:last+1, 1])[:, :3, 3]])
        for old in footprints:
            if np.linalg.norm(path[:, None]-old, axis=-1).min() <= 8:
                raise ValueError('spatial block buffers overlap')
        footprints.append(path)
        result.append(dict(id=fid((cam, i)), split='development' if j < 2 else 'evaluation', frames=list(map(fid, keys)), scans=ids,
                           span_s=float(np.ptp(spins.index[ids, 1]))))
    return result


def static_packet(path, count, tiny):
    route = Route()
    spins = Spins(route)
    ws = windows(route, spins, count)
    original = json.loads((GATE1A/'manifest.json').read_bytes())
    pairs = {k: original['eval_pairs_'+k][:1 if tiny else 12] for k in ('near_medium', 'wide_baseline')}
    revisit_names = {p[k] for group in pairs.values() for p in group for k in ('a', 'b')}
    names = sorted({n for w in ws for n in w['frames']} | revisit_names)
    maps = [cv2.fisheye.initUndistortRectifyMap(
        np.array(s['camera_matrix']['data']).reshape(3, 3), np.array(s['distortion_coefficients']['data']),
        np.eye(3), K, SIZE, cv2.CV_32FC1) for s in route.intr]
    m = dict(schema=3, K=K.tolist(), size=SIZE, frames={}, windows=ws, revisit=pairs,
             ring_rule='observed physical_id % 4 == 0', calibration=route.cal,
             observed_trajectory='TLS reference, per-return deskew', block_buffer_m=4,
             has_lio=False, smoke_packet=tiny)
    with tarfile.open(path, 'w') as tar:
        for name in names:
            cam, i = int(name[3]), int(name.split('_')[1])
            src = route.files[cam][i]
            native = cv2.imread(str(src))
            assert native.shape[:2] == (1080, 1440)
            ok, buf = cv2.imencode('.jpg', cv2.remap(native, *maps[cam], cv2.INTER_LINEAR),
                                   [cv2.IMWRITE_JPEG_QUALITY, 98])
            assert ok
            add(tar, 'rgb/'+name+'.jpg', buf.tobytes())
            t = route.times[cam, i]
            scan = int(abs(spins.index[:, 1]-t).argmin())
            obs, _ = spins.split(scan)
            xyz = transform(obs['world'], np.linalg.inv(route.wc[cam, i]))
            xyz = xyz[xyz[:, 2] > .5]
            uv = (xyz @ K.T)[:, :2]/xyz[:, 2:]
            inside = ((uv >= 0) & (uv < np.array(SIZE)-1)).all(1)
            add(tar, f'observed/{name}.npz', array_bytes(xyz=xyz[inside].astype('f4')))
            if name in revisit_names:
                # Gate 1A-ext keeps the original dense source LiDAR measurement
                # stream. Isolate it from every 1B-0 physics and update loader.
                row = abs(route.fast[:, 0]-t).argmin()
                cloud = np.fromfile(route.scans[row], '<f4').reshape(-1, 4)[:, :3]
                distance = np.linalg.norm(cloud, axis=1)
                pose = np.linalg.inv(route.wc[cam, i])@route.world_lidar(route.fast[row, 0])[0]
                cloud = transform(cloud[(distance > .7) & (distance < 30)], pose)
                cloud = cloud[cloud[:, 2] > .5]
                uv = (cloud@K.T)[:, :2]/cloud[:, 2:]
                inside = ((uv >= 0) & (uv < np.array(SIZE)-1)).all(1)
                cloud, uv = cloud[inside], uv[inside]
                order = np.argsort(cloud[:, 2], kind='stable')
                cells = (uv[order]//3).astype(int)
                _, first = np.unique(cells[:, 0]+224*cells[:, 1], return_index=True)
                add(tar, f'revisit_surface/{name}.npz', array_bytes(xyz=cloud[order[first]].astype('f4')))
            m['frames'][name] = dict(timestamp=t, native=src.name, scan=scan,
                                     T_world_cam=route.wc[cam, i].tolist())
        for w in ws:
            for i in w['scans']:
                obs, held = spins.split(i)
                add(tar, f'scans/{i}.npz', array_bytes(**obs, start=spins.index[i, 0]))
                if i == w['scans'][-1]:
                    add(tar, f'scoring/{i}.npz', array_bytes(**held, start=spins.index[i, 0]))
        add(tar, 'manifest.json', json.dumps(m, allow_nan=False).encode())


def attach_lio(base, dest, poses, sidecar):
    rows = np.loadtxt(poses, ndmin=2)
    side = np.fromfile(sidecar, SIDECAR)
    ids = rows[:, -1].astype(int)
    if (sidecar.stat().st_size != len(rows)*SIDECAR.itemsize or not np.array_equal(side['scan'], ids)
            or not np.allclose(side['time'], rows[:, 0], rtol=0, atol=2e-6)
            or np.any(np.diff(rows[:, 0]) <= 0) or np.any(np.diff(ids) <= 0)):
        raise ValueError('incomplete or misaligned pose and sidecar streams')
    for field in ('prior_imu', 'post_lidar', 'P_minus', 'H_lio'):
        if not np.isfinite(side[field]).all():
            raise ValueError(f'non-finite sidecar {field}')
    np.testing.assert_allclose(rows[:, 1:8], side['post_lidar'], rtol=0, atol=1e-7)
    index = dict(zip(ids, range(len(ids))))
    times = rows[:, 0]
    slerp = Slerp(times, Rotation.from_quat(rows[:, 4:8]))
    def lidar(t):
        T = np.eye(4)
        T[:3, :3] = slerp(t).as_matrix()
        T[:3, 3] = [np.interp(t, times, col) for col in rows[:, 1:4].T]
        return T
    with tarfile.open(base) as source, tarfile.open(dest, 'w') as out:
        for info in source:
            if info.name != 'manifest.json':
                out.addfile(info, source.extractfile(info))
        m = json.load(source.extractfile('manifest.json'))
        for name, f in m['frames'].items():
            T = lidar(f['timestamp']) @ np.linalg.inv(m['calibration'][name[:4]]['T_cam_lidar'])
            f['T_lio_cam'] = T.tolist()
            f['lio_prior_row'] = int(np.abs(times-f['timestamp']).argmin())
        used = sorted({i for w in m['windows'] for i in w['scans']} |
                      {m['frames'][n]['scan'] for w in m['windows'] for n in w['frames']})
        for i in used:
            cloud = poses.parent/'deskew'/f'{i:06d}.bin'
            raw = np.fromfile(cloud, '<f4').reshape(-1, 4)
            if not len(raw) or not np.isfinite(raw).all():
                raise ValueError(f'invalid sparse deskew {i}')
            add(out, f'lio/{i}.npz', array_bytes(xyz=raw[:, :3], T_world_lidar=lidar(times[index[i]])))
        add(out, 'lio/poses.txt', poses.read_bytes())
        add(out, 'lio/sidecar.bin', sidecar.read_bytes())
        m.update(has_lio=True, lio_covariance='independent endpoint marginal approximation; no cross-time covariance')
        add(out, 'manifest.json', json.dumps(m, allow_nan=False).encode())


def build(output=DEST, count=15, tiny=False, poses=None, sidecar=None):
    if bool(poses) != bool(sidecar):
        raise ValueError('supply both --lio-poses and --lio-sidecar')
    output.mkdir(parents=True, exist_ok=True)
    base = output/f'tls-v3-{count}-{"tiny" if tiny else "all"}.tar'
    final = output/'oq01_gate1b0_data.tar'
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch)/'packet.tar'
        if not base.exists():
            static_packet(stage, count, tiny)
            os.replace(stage, base)
        if poses:
            attach_lio(base, stage, poses, sidecar)
        else:
            os.link(base, stage)
        os.replace(stage, final)
    return final


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    parser.add_argument('--windows', type=int, default=15)
    parser.add_argument('--tiny', action='store_true', help='pack one pair of each revisit regime')
    parser.add_argument('--lio-poses', type=Path)
    parser.add_argument('--lio-sidecar', type=Path)
    args = parser.parse_args()
    print(build(args.output, args.windows, args.tiny, args.lio_poses, args.lio_sidecar))
