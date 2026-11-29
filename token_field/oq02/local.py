"""OQ02 input adapters for the frozen CPU estimators."""
from functools import partial
import json
import os
from pathlib import Path
import sys
import tarfile

import numpy as np
from token_field.oq02.stage import ROOT, INPUT, OUT, STAGE, budget


def clock():
    with tarfile.open(OUT/'bundle/oq02_cam0.tar') as f:
        meta=json.load(f.extractfile('manifest.json'))
    ids=meta['cam0']
    return ids,np.array([meta['frames'][k]['timestamp'] for k in ids])


def freeze_npz(path, **items):
    tmp=path.with_suffix('.partial')
    with tmp.open('xb') as f:
        np.savez_compressed(f,**items)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def d2(rings):
    from token_field.stage1_diag import assets, event_graph_map, field, replay, vce_graph
    from token_field.stage0_implicit import oq01_io as io
    from token_field.stage3_loop.s32_graph import ReanchorGraph
    assert sys.executable=='/home/asus/miniconda3/envs/lingbot-map/bin/python' and sys.dont_write_bytecode
    assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')) and os.environ['CUDA_VISIBLE_DEVICES']==''
    dest=OUT/'d2'
    dest.mkdir(exist_ok=True)
    budget(dest, 100_000_000)
    ids,t=clock()
    # 'oq01' is the frozen dispatch key for an Oxford rig with physical spin knots.
    # Substitute the OQ02 file paths at the I/O boundary only.
    assets.packet=lambda name: (ids,t)
    assets.ART=OUT/'artifacts'
    assets.load_oq01_imu=partial(io.load_oq01_imu,STAGE)
    assets.load_oq01_calib=partial(io.load_oq01_calib,STAGE)
    replay.OQ01SpinReader=partial(io.OQ01SpinReader,STAGE)
    replay.load_oq01_calib=assets.load_oq01_calib
    d=assets.observations('oq02',1)
    d.update(ci=assets.load_oq01_calib()['T_ci'],imu=assets.load_oq01_imu())
    frozen=json.loads((ROOT/'runs/stage1-diag2-20261128/inputs/visual_calibration.json').read_text())
    event_graph_map.development=lambda: (np.array(frozen['visual_joint_second_moment']), frozen['depth_log_sd'], frozen['calibration_clips'])
    # Only use the archived binary if the frozen loader would leave it untouched.
    assert (field.OUT/'first_return.so').stat().st_mtime >= Path(field.__file__).with_name('first_return.cpp').stat().st_mtime
    history=[]
    class Observe(vce_graph.VarianceGraph):
        capture_design=ReanchorGraph.capture_design
        def __init__(self,*args):
            super().__init__(*args,path=dest/f'{rings}r.windows.jsonl')
            self.odom,self.covs,self.raw_live=[],[],[]
            self.base_observe=self.online.observe
            self.online.observe=self.capture_design
            history.append(self)
        def publish(self,items):
            super().publish(items)
            self.raw_live.extend(self.live[c].copy() for c,k,z in items)
    replay.EventGraphMAP=Observe
    prediction, diag=replay.replay('oq01',1,rings,False,inputs=d)
    g,=history
    assert np.array_equal(prediction['t'],t) and len(g.covs)==len(t)-1
    np.testing.assert_allclose(prediction['live'],prediction['camera0_from_initial_chart']@np.array(g.raw_live),rtol=0,atol=1e-12)
    g.logfile.close()
    freeze_npz(dest/f'{rings}r.npz',**prediction,odom_Z=np.array(g.odom),odom_cov=np.array(g.covs))
    (dest/f'{rings}r.json').write_text(json.dumps(diag,allow_nan=False)+'\n')


def fast(rings):
    import shutil
    import yaml
    from token_field.bench import run_fastlio_ring_sweep as bench
    bench.OUT=OUT/'fastlio'
    name=f'ring{rings:02}'
    sub=bench.OUT/'inputs'/name
    sub.mkdir(parents=True)
    scans=np.loadtxt(INPUT/'scan_index.txt')
    step=64//rings
    budget(sub,(0 if step==1 else int((INPUT/'spins.bin').stat().st_size/step*1.3))+150_000_000)
    # Docker bind mounts cannot dereference absolute symlinks outside /input.
    # Hard links share immutable raw data on this filesystem.
    os.link(INPUT/'imu.txt',sub/'imu.txt')
    if step==1:
        for n in ('fast.yaml','scan_index.txt','spins.bin'):
            os.link(INPUT/n,sub/n)
    else:
        cfg=yaml.safe_load((INPUT/'fast.yaml').read_text())
        cfg['preprocess']['scan_line']=rings
        cfg['point_filter_num']=1
        (sub/'fast.yaml').write_text(yaml.safe_dump(cfg))
        with (INPUT/'spins.bin').open('rb') as src, (sub/'spins.bin').open('xb') as dst, (sub/'scan_index.txt').open('x') as idx:
            for start,end,count,maxring in scans:
                t,n=bench.HEADER.unpack(src.read(12))
                assert (t,n)==(start,count)
                raw=np.frombuffer(src.read(n*24),'<f4').reshape(n,6)
                pts=raw[raw[:,5].astype(int)%step==0]
                pts[:,5]/=step
                budget(sub,12+pts.nbytes,False)
                dst.write(bench.HEADER.pack(t,len(pts)))
                dst.write(pts.tobytes())
                idx.write(f'{t:.9f} {t+float(pts[-1,4]):.9f} {len(pts)} {int(pts[:,5].max())}\n')
            assert not src.read(1)
    # Keep the released FAST-LIO trajectory. The shared scoring callback is deferred.
    bench.score=lambda *args: {}
    result=bench.replay(name,(clock()[1],))
    result.pop('metrics',None)
    if result['status']=='scored': result['status']='predicted'
    (bench.OUT/f'{name}.json').write_text(json.dumps(result,indent=2)+'\n')
    if step != 1:
        (sub/'spins.bin').unlink()
    if result['status']!='predicted':
        raise RuntimeError(result)
    print(name,result['pose_rows'],flush=True)


if __name__=='__main__':
    {'d2':d2,'fast':fast}[sys.argv[1]](int(sys.argv[2]))
