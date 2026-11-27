"""Recompute paired range metrics and camera-trajectory scores from downloaded arrays."""
import csv
import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import torch

from metrics import stats, trajectory


ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/token-field-gate-m0'
RESULTS=RUN/'gpu'


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_initialized()
    digest=(RUN/'results.tar.sha256').read_text().split()[0]
    assert hashlib.sha256((RUN/'results.tar').read_bytes()).hexdigest()==digest
    runtime=json.loads((RESULTS/'runtime.json').read_bytes())
    assert runtime['abot_load']==runtime['pi3x_load']=='strict=True'
    windows=json.loads((RESULTS/'windows.json').read_bytes())
    metrics=windows['metrics']
    arms={'angular16','angular8','b7_16','b7_8'}
    for model in ('abot','pi3x_rgb','pi3x_sparse'):
        for ring in (16,8):
            for mode in ('per_frame','shipped' if model=='pi3x_sparse' else 'prefix'):
                for render in ('K','native'):
                    arms.add(f'{model}/{ring}/{mode}/{render}')
    assert set(metrics)==arms
    with tarfile.open(RUN/'oq01_m0_data.tar') as t:
        m=json.load(t.extractfile('manifest.json'))
        ids=[w['id'] for w in m['windows'] if w['split']=='evaluation']
        assert windows['eval_ids']==ids and len(ids)==13
        def read(k):
            with np.load(io.BytesIO(t.extractfile('score/'+k+'.npz').read())) as a:
                return dict(a)
        rows=[read(k) for k in ids]
        score={k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
        truth=np.array([m['frames'][k]['T_world_cam'] for k in m['cam0']])
        controls={str(k):trajectory(read('fast'+str(k))['poses'],truth) for k in (64,16,8)}
    assert len(score['reference'])==6656 and score['frustum'].sum()==1104
    with np.load(RESULTS/'ranges.npz') as ranges,(RUN/'paired_metrics.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['arm','subset','rays','hits','coverage_pct','capped_cm','median_hit_cm','p90_hit_cm','success_5_pct','success_10_pct','success_15_pct','signed_log_z_bias','bias_n'])
        for arm in sorted(arms):
            pred=np.concatenate([ranges[k+'__'+arm] for k in ids])
            for subset,mask in [('frustum',score['frustum']),('all',np.ones(len(pred),bool))]:
                ref=score['reference'][mask]
                s=stats(pred[mask],ref,score['origin'][mask,2],score['direction'][mask,2])
                for key,value in s.items():
                    np.testing.assert_allclose(value,metrics[arm][subset][key],rtol=2e-6,atol=2e-6)
                writer.writerow([arm,subset,s['n'],s['hits'],s['coverage_pct'],s['capped_cm'],s['median_cm'],s['p90_cm'],
                                 *s['success_pct'],s['log_z_bias'],s['bias_count']])
    track=json.loads((RESULTS/'trajectory.json').read_bytes())
    with np.load(RESULTS/'trajectory.npz') as seq:
        assert len(seq['ms'])==352 and np.isfinite(seq['ms']).all() and np.all(seq['ms']>0)
        np.testing.assert_array_equal(seq['timestamps'],[m['frames'][k]['timestamp'] for k in m['cam0']])
        np.testing.assert_array_equal(seq['T_world_cam'],truth)
        np.testing.assert_allclose(seq['raw_poses'][:,:3,3].astype('f8')*track['prefix_scale'],seq['scaled_poses'][:,:3,3])
        probes={'abot':(trajectory(seq['scaled_poses'],truth),track['abot'])}
        probes.update({k:(v,track['fastlio_common_times_cam0'][k]) for k,v in controls.items()})
        for key,(fresh,archived) in probes.items():
            for field,value in fresh.items():
                if isinstance(value,dict):
                    for s,v in value.items():
                        np.testing.assert_allclose(v,archived[field][s])
                else:
                    np.testing.assert_allclose(value,archived[field])
        for group,row in zip(np.array_split(seq['s_t'],4),track['quarters']):
            np.testing.assert_allclose(np.median(np.log(group/track['prefix_scale'])),-row['median_signed_log_z_error'])
    manifest=ROOT/'reports/token-surface/manifest.json'
    files=json.loads(manifest.read_bytes())['files']
    assert len(files)==40 and all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==h for n,h in files.items())
    subprocess.run(['git','-c',f'safe.directory={ROOT}','diff','HEAD','--exit-code'],cwd=ROOT,check=True)
    assert not torch.cuda.is_initialized()
    print(f'{len(arms)} arms x 2 subsets, 13 paired blocks, 352 poses, SHA-256 {digest}, 40/40 manifest, clean diff, CUDA uninitialized')


if __name__=='__main__':
    main()
