"""Single-process CPU replay with the unchanged archived D2 runtime."""
import argparse
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import sys
import time

PYTHON="/home/asus/miniconda3/envs/lingbot-map/bin/python"
assert sys.executable==PYTHON and sys.dont_write_bytecode
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
assert all(os.environ.get(k)=="1" for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"))
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from token_field.stage1_diag2 import round2
from token_field.stage1_diag import assets,event_graph_map,replay,run_stage1,vce_graph
from token_field.stage3_loop.integrity import OUT,D2,digest
import numpy as np


def check_control(dest,case):
    arrays={}
    with np.load(dest/(case+".npz")) as x, np.load(D2/(case+".npz")) as y:
        assert set(x.files)==set(y.files)
        for key in x:
            a,b=x[key],y[key]
            same=a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
            arrays[key]=dict(identical=same,shape=a.shape,dtype=str(a.dtype),
                 replay_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
                 reference_sha256=hashlib.sha256(b.tobytes()).hexdigest())
    log=case+".windows.jsonl"
    check=dict(arrays=arrays,all_arrays_bitwise=all(v["identical"] for v in arrays.values()),
               window_log_bitwise=digest(dest/log)==digest(D2/log),executable=sys.executable,numpy=np.__version__)
    run_stage1.write(OUT/"bitwise_control.json",check)
    assert len(arrays)==17 and check["all_arrays_bitwise"] and check["window_log_bitwise"],check
    print("bitwise control: 17 arrays and VCE window log identical",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("arm",choices=["control","loop"])
    p.add_argument("rings",type=int,choices=[64,16,8,4,0])
    args=p.parse_args()
    assert (OUT/"protected-before.sha256").exists() and (OUT/"predeclared_reading.md").exists()
    case=("oq01",1,args.rings,False); label=run_stage1.label(case)
    dest=OUT/args.arm; dest.mkdir(exist_ok=True)
    assets.packet=round2.clock_only
    event_graph_map.development=round2.frozen_calibration
    cls=vce_graph.VarianceGraph
    if args.arm=="control":
        assert args.rings==8
    else:
        ctl=json.loads((OUT/"bitwise_control.json").read_text())
        assert ctl["all_arrays_bitwise"] and ctl["window_log_bitwise"]
        from token_field.stage3_loop.loop_graph import LoopGraph
        cls=partial(LoopGraph,record_path=dest/(label+".factor.json"))
    replay.EventGraphMAP=partial(cls,path=dest/(label+".windows.jsonl"))
    started=time.monotonic()
    _,row=run_stage1.run(case,dest)
    if args.arm=="control":
        check_control(dest,label)
    print(label,args.arm,"wall seconds",time.monotonic()-started,flush=True)

if __name__=="__main__":
    main()
