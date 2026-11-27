"""Build the offline OQ01 Gate 1A packet. Run from any directory on CPU."""
import argparse
import hashlib
import io
import json
import tarfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/long-oxford"
DATA = Path("/home/asus/datasets/oxford_spires")
MAPS = ROOT / "runs/token-surface/route"
DEST = ROOT / "runs/token-field-gate1a-001"
K = np.array([[168., 0, 167.5], [0, 168., 125.5], [0, 0, 1.]])
SIZE = (336, 252)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transform(x, pose):
    return x @ pose[:3, :3].T + pose[:3, 3]


def angle(x, y):
    cos = (x*y).sum(-1) / (np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1))
    return np.rad2deg(np.arccos(np.clip(cos, -1, 1)))


def fid(key):
    return 'cam%d_%04d' % key


class Route:
    def __init__(self):
        fastdir = RUN / 'rate10/fast'
        self.fast = np.loadtxt(fastdir / 'poses.txt')
        self.scans = sorted((fastdir / 'deskew').glob('*.bin'))
        ids = self.fast[:, -1].astype(int)
        assert np.array_equal(ids, [int(p.stem) for p in self.scans])
        index = np.loadtxt(RUN / 'input/scan_index.txt')
        self.scan_end_error = np.max(np.abs(index[ids, 1] - self.fast[:, 0]))
        assert self.scan_end_error < .002 and np.all(np.diff(self.fast[:, 0]) > 0)
        raw = np.loadtxt(RUN / 'raw/gt-tum.txt')
        self.gt, unique = np.unique(raw[:, 0], return_index=True)
        self.base = raw[unique, 1:4]
        self.rot = Slerp(self.gt, Rotation.from_quat(raw[unique, 4:8]))
        self.bl = np.diag([-1., -1., 1., 1.])
        self.bl[2, 3] = .124
        self.cal = yaml.safe_load((RUN / 'raw/cam-lidar-imu.yaml').read_text())
        self.intr = []
        self.rectify = []
        self.files = []
        self.camera_counts = []
        for cam in range(3):
            name = f'cam{cam}'
            spec = yaml.safe_load((DATA / 'calib' / (name+'.yaml')).read_text())
            self.intr.append(spec)
            self.rectify.append(cv2.fisheye.initUndistortRectifyMap(
                np.array(spec['camera_matrix']['data']).reshape(3, 3),
                np.array(spec['distortion_coefficients']['data']), np.eye(3), K, SIZE, cv2.CV_32FC1))
            files = sorted((DATA / 'observatory_quarter_01/images' / name).glob('*.jpg'))
            self.camera_counts.append(len(files))
            self.files.append([p for p in files if self.fast[0,0] <= float(p.stem) <= self.fast[-1,0]])
        times = [np.array([float(p.stem) for p in files]) for files in self.files]
        ids = [np.abs(t[:, None]-times[0]).argmin(0) for t in times]
        good = np.logical_and.reduce([abs(t[idx]-times[0]) < .026 for t, idx in zip(times, ids)])
        self.files = [[files[j] for j in ix[good]] for files, ix in zip(self.files, ids)]
        self.times = np.stack([t[ix[good]] for t, ix in zip(times, ids)])
        self.wc = np.stack([self.world_lidar(t) @ np.linalg.inv(self.cal[f'cam{c}']['T_cam_lidar'])
                            for c, t in enumerate(self.times)])
        visits_file = ROOT / 'runs/late-loop/visits.json'
        self.visits = json.loads(visits_file.read_text())
        assert self.times.shape[1] == self.visits['frames']
        for event in self.visits['events']:
            np.testing.assert_allclose(self.times[event['cameras'], event['indices']], event['times'], rtol=0, atol=1e-6)
        rows = [json.loads(x) for x in (MAPS / 'frames.jsonl').read_text().splitlines()]
        self.cache = {}
        for row in rows:
            i = row['frame']
            assert abs(self.times[0, i] - row['time']) < 1e-6
            if 'frozen' in row['maps']:
                self.cache[0, i] = MAPS / 'maps' / row['maps']['frozen']['file']

    def world_lidar(self, t):
        t = np.atleast_1d(t)
        ix = np.searchsorted(self.gt, t)
        assert ix.min() > 0 and ix.max() < len(self.gt)
        assert np.max(self.gt[ix] - self.gt[ix-1]) < .25
        base = np.tile(np.eye(4), (len(t), 1, 1))
        base[:, :3, :3] = self.rot(t).as_matrix()
        base[:, :3, 3] = np.stack([np.interp(t, self.gt, v) for v in self.base.T], axis=1)
        return base @ self.bl

    @lru_cache(maxsize=512)
    def hits(self, key):
        t = self.times[key]
        row = abs(self.fast[:, 0] - t).argmin()
        ts = self.fast[row, 0]
        assert abs(t-ts) <= .052
        scan = np.fromfile(self.scans[row], '<f4').reshape(-1, 4)[:, :3]
        dist = np.linalg.norm(scan, axis=1)
        scan = scan[(dist > .7) & (dist < 30)]
        wl = self.world_lidar(ts)[0]
        world = transform(scan, wl)
        xyz = transform(world, np.linalg.inv(self.wc[key]))
        valid = xyz[:, 2] > .5
        xyz, world = xyz[valid], world[valid]
        uv = (xyz @ K.T)[:, :2] / xyz[:, 2:]
        valid = ((uv >= 0) & (uv < np.array(SIZE)-1)).all(1)
        uv, xyz, world = uv[valid], xyz[valid], world[valid]
        order = np.argsort(xyz[:, 2], kind='stable')
        cell = (uv[order] // 3).astype(int)
        _, first = np.unique(cell[:, 0]+112*cell[:, 1], return_index=True)
        j = order[first]
        return dict(uv=uv[j].astype('f4'), xyz_cam=xyz[j].astype('f4'), xyz_world=world[j].astype('f4')), row

    @lru_cache(maxsize=512)
    def tree(self, key):
        return cKDTree(self.hits(key)[0]['xyz_world'])

    def geometry(self, a, b):
        ca, cb = self.wc[a], self.wc[b]
        xa, xb = ca[:3, 3], cb[:3, 3]
        za, zb = ca[:3, 2], cb[:3, 2]
        return dict(distance_m=float(np.linalg.norm(xa-xb)), axis_deg=float(angle(za, zb)),
                    yaw_deg=float(angle(za[:2], zb[:2])), delta_t_s=float(abs(self.times[a]-self.times[b])))

    def overlap(self, a, b, info):
        ha = self.hits(a)[0]
        d, _ = self.tree(b).query(ha['xyz_world'], distance_upper_bound=.25)
        valid = d < .25
        xyz = ha['xyz_world'][valid]
        info.update(overlap_hits=int(valid.sum()), source_hits=len(d),
                    overlap_patches=len(np.unique((ha['uv'][valid]//14).astype(int), axis=0)),
                    median_ray_deg=float(np.median(angle(xyz-self.wc[a][:3, 3],
                                                         xyz-self.wc[b][:3, 3]))) if len(xyz) else None)
        return dict(a=fid(a), b=fid(b), **info)

    def positives(self):
        fixed = ((0, 36), (0, 300))
        visits = [(tuple((ca, i)), tuple((cb, j))) for ca, i, cb, j, *_ in self.visits['archive']]
        near, wide, used = [], [], set()
        rng = np.random.default_rng(1126)
        for regime, out in [('near', near), ('wide', wide)]:
            choices = []
            for i in range(3, 49, 2):
                for j in range(215, 315, 2):
                    for ca in range(3):
                        for cb in range(3):
                            choices.append(((ca, i), (cb, j)))
            rng.shuffle(choices)
            # The named pair is mandatory. Visit records seed a few independent candidates.
            anchor = fixed if regime == 'near' else ((0, 30), (0, 216))
            side_visits = [pair for pair in visits[::13] if all(k[0] != 0 for k in pair)]
            for a, b in [anchor, *side_visits, *choices]:
                if len(out) == 12:
                    break
                if a in used or b in used:
                    continue
                g = self.geometry(a, b)
                if g['delta_t_s'] < 40 or g['distance_m'] > 12:
                    continue
                if regime == 'near' and max(g['yaw_deg'], g['axis_deg']) >= 30:
                    continue
                if regime == 'wide' and not (30 <= g['axis_deg'] <= 120):
                    continue
                departure = np.linalg.norm(self.wc[0,a[1]:b[1]+1,:3,3]-self.wc[0,a[1],:3,3], axis=1).max()
                if departure <= 15:
                    continue
                g['intervening_departure_m'] = float(departure)
                rec = self.overlap(a, b, g)
                if rec['overlap_hits'] < 40 or rec['overlap_patches'] < 9:
                    continue
                if regime == 'near' and rec['median_ray_deg'] >= 30:
                    continue
                if regime == 'wide' and not 30 <= rec['median_ray_deg'] <= 120:
                    continue
                used.update((a, b))
                out.append(rec)
            assert len(out) == 12, (regime, len(out))
        assert (near[0]['a'], near[0]['b']) == tuple(map(fid, fixed))
        return near, wide, used


def array_bytes(**arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def build(output):
    cv2.setNumThreads(1)
    route = Route()
    near, wide, positive_keys = route.positives()
    # Dedicated negative segments, separate from both revisit traversals and PCA.
    left = [(0, 72), (1, 75), (0, 82), (2, 85), (0, 92), (1, 95)]
    right = [(0, 178), (1, 181), (0, 186), (2, 189), (1, 193), (2, 197)]
    negatives = []
    for a in left:
        for b in right:
            rec = route.overlap(a, b, route.geometry(a, b))
            if rec['distance_m'] > 15 and rec['overlap_hits'] == 0:
                negatives.append(rec)
    assert len(negatives) >= 20
    neg_ids = {r[k] for r in negatives for k in ('a','b')}
    neg_keys = [k for k in left+right if fid(k) in neg_ids]
    eval_keys = sorted(positive_keys | set(neg_keys))
    # Audit the distractors for every query independently (including the cache-only gallery).
    galleries = {}
    for rec in near + wide:
        a = next(k for k in positive_keys if fid(k) == rec['a'])
        gallery = []
        for b in neg_keys:
            g = route.overlap(a, b, route.geometry(a, b))
            if g['distance_m'] > 15 and g['overlap_hits'] == 0:
                gallery.append(g)
        assert len(gallery) >= 5
        galleries[fid(a)] = gallery
    candidates = [(cam, i) for i in range(112, 167) for cam in range(3)]
    def gaps(k):
        return (min(abs(route.times[k]-route.times[e]) for e in eval_keys),
                min(np.linalg.norm(route.wc[k][:3,3]-route.wc[e][:3,3]) for e in eval_keys))
    eligible = [k for k in candidates if gaps(k)[0] > 12 and gaps(k)[1] > 15]
    cached = [k for k in eligible if k in route.cache]
    other = [k for k in eligible if k not in route.cache]
    fit = sorted([cached[j] for j in np.linspace(0,len(cached)-1,3,dtype=int)] +
                 [other[j] for j in np.linspace(0,len(other)-1,57,dtype=int)])
    assert len(set(fit)) == 60 and not set(fit).intersection(eval_keys)
    cached_fit = [k for k in fit if k in route.cache]
    assert len(cached_fit) >= 2
    paths = [RUN/'raw/gt-tum.txt', RUN/'rate10/fast/poses.txt', RUN/'input/scan_index.txt',
             RUN/'raw/cam-lidar-imu.yaml', MAPS/'frames.jsonl', ROOT/'runs/late-loop/visits.json',
             *(DATA/'calib'/f'cam{c}.yaml' for c in range(3))]
    manifest = dict(schema=1, sequence='observatory_quarter_01', pca_fit_frames=list(map(fid,fit)),
                    eval_pairs_near_medium=near, eval_pairs_wide_baseline=wide, hard_negatives=negatives,
                    retrieval_distractors=galleries, frames={}, K=K.tolist(), size=SIZE,
                    T_base_lidar=route.bl.tolist(), extrinsics=route.cal, raw_intrinsics=route.intr,
                    camera_jpg_counts=route.camera_counts, synchronized_triplets=route.times.shape[1],
                    pose_convention='T_world_cam; TLS translation linear and quaternion SLERP at exact exposure and scan-end times',
                    provenance={str(p):digest(p) for p in paths},
                    scan_end_max_error_s=route.scan_end_error,
                    overlap_definition='30 m range, rectified 336x252 field, front hit per 3x3 cell; world NN <0.25m',
                    pca_min_time_gap_s=min(gaps(k)[0] for k in fit),
                    pca_min_space_gap_m=min(gaps(k)[1] for k in fit))
    output.mkdir(exist_ok=True,parents=True)
    final = output/'oq01_gate1a_data.tar'
    tmp = final.with_suffix('.partial')
    with tarfile.open(tmp,'w') as tar:
        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info,io.BytesIO(data))
        for key in fit + eval_keys:
            name = fid(key)
            cam, i = key
            path = route.files[cam][i]
            hits, row = route.hits(key)
            image = cv2.remap(cv2.imread(str(path)), *route.rectify[cam], cv2.INTER_LINEAR)
            # A high-quality JPEG of the calibrated crop; preserve original file identity.
            ok, jpg = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,95])
            assert ok
            add(f'rgb/{name}.jpg',jpg.tobytes())
            if key in fit:
                hits = {field: x[::8] for field, x in hits.items()}
            add(f'hits/{name}.npz',array_bytes(**hits))
            scan = route.scans[row]
            frame = dict(index=i,cam=cam,source_jpg=str(path),source_jpg_sha256=digest(path),
                         scan=str(scan),scan_sha256=digest(scan),scan_id=int(scan.stem),
                         timestamp=route.times[key], scan_timestamp=route.fast[row,0],
                         T_world_cam=route.wc[key].tolist(),T_world_lidar_scan=route.world_lidar(route.fast[row,0])[0].tolist())
            if key in route.cache:
                cache = route.cache[key]
                with np.load(cache) as f:
                    assert int(f['frame'])==i and np.array_equal(f['rgb'],image[:,:,::-1]) and np.array_equal(f['K'],K)
                    if key in fit:
                        member = f'fit_tokens/{name}.npz'
                        add(member,array_bytes(patches=f['tokens'][-1,-432:]))
                    else:
                        member = 'lingbot/'+cache.name
                        add(member,cache.read_bytes())
                frame.update(cache=member,cache_source=str(cache),cache_sha256=digest(cache))
            manifest['frames'][name] = frame
        content = json.dumps(manifest,indent=2,allow_nan=False).encode()
        add('manifest.json',content)
    tmp.replace(final)
    (output/'manifest.json').write_bytes(content)
    (output/'oq01_gate1a_data.sha256').write_text(digest(final)+'  '+final.name+'\n')
    print('fit/near/wide/neg, cached fit, frames, bytes:',len(fit),len(near),len(wide),len(negatives),len(cached_fit),len(manifest['frames']),final.stat().st_size)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=DEST)
    build(parser.parse_args().output)
