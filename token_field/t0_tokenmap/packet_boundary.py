"""Evaluator-side allowlist export from the mixed M1 archive. No score member is opened."""
import argparse
import io
import json
import tarfile
import numpy as np
from token_field.m1.raster_codec import decode
from .common import M1, OUT, RAW, save_json

def prepare(split):
    if split == 'evaluation':
        assert (OUT/'development'/'verified.json').is_file()
    dest = OUT/split
    assert not (dest/'packets.json').exists() and not (dest/'opened.json').exists()
    dest.mkdir(exist_ok=True)
    index = np.loadtxt(RAW/'input/scan_index.txt')
    with tarfile.open(M1) as tar:
        m = json.load(tar.extractfile('manifest.json'))
        windows = [w for w in m['windows'] if w['split'] == split]
        all_targets = {w['id'] for w in m['windows']}
        target_spins = {w['scans'][-1] for w in m['windows']}
        packets = []
        for w in windows:
            a,b,c = w['frames']
            ids = [m['frames'][n]['scan'] for n in (a,b,c)]
            times = [m['frames'][n]['timestamp'] for n in (a,b,c)]
            assert c == w['id'] and c[:4] == a[:4] == b[:4]
            assert times[0] < times[1] < times[2] and ids[0] <= ids[1] < ids[2] == w['scans'][-1]
            scans = list(range(w['scans'][0], ids[1]+1))
            assert not (target_spins & set(scans)) and {a,b}.isdisjoint(all_targets)
            assert {ids[0],ids[1]}.isdisjoint(target_spins)
            assert index[ids[0],1] <= times[0] < index[ids[0]+1,1]
            assert index[scans[-1],1] <= times[1] < index[ids[1]+1,1]
            folder = dest/c
            folder.mkdir(exist_ok=True)
            assert not (folder/'features.npz').exists()
            for n in [a,b]:
                image = folder/(n+'.jpg')
                raster = folder/(n+'_rasters.npz')
                if not image.exists():
                    image.write_bytes(tar.extractfile('rgb/'+n+'.jpg').read())
                if raster.exists():
                    continue
                def arrays(key):
                    with np.load(io.BytesIO(tar.extractfile(f'{key}/{n}.npz').read())) as f:
                        return dict(f)
                obs = decode(arrays('obs'), arrays('extra'))
                # On these past complete spins, 64_wh is losslessly encoded full-ring data.
                obs64 = '64' if 'idx64' in obs else '64_wh'
                clean = {p+str(r):obs[p+(obs64 if r==64 else str(r))]
                         for p in ('idx','z') for r in (4,8,64)}
                np.savez(folder/(n+'_rasters.npz'), **clean)
            camj = m['calibration'][c[:4]]['T_cam_lidar']
            packets.append(dict(id=c, sources=[a,b], source_times=times[:2],
                source_spins=ids[:2], cutoff=times[1], spins=scans,
                K=m['K'], size=m['size'], T_camj_lidar=camj,
                T_cam0_lidar=m['calibration']['cam0']['T_cam_lidar']))
        save_json(dest/'packets.json', packets)
        # Separate identity/clock metadata for the evaluator only.
        save_json(dest/'queries.json', {w['id']:dict(spin=w['scans'][-1],
                  time=m['frames'][w['id']]['timestamp']) for w in windows})
    print('allowlisted source packets',split,len(packets))

if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['development','evaluation'])
    prepare(p.parse_args().split)
