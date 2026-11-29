"""S2-2 runner. Retired payloads and all reader operations use the frozen S2-1 code."""
import gc
import json
import os
from pathlib import Path
import shutil
import socket
import time
import numpy as np
import torch

from . import s21_memory as mem
from . import s22_eval as ev
from .s21_store import Bank, files_for
from .s21_stream import trajectory
from .s22_inputs import ARMS, EVENTS, images


class RawCapture(Bank):
    """Record the D writer's retired BF16 KV only. Explicit merge needs no TTT traces."""
    def capture(self,layer,t,q,k,v,live_k,live_v):
        if 0<=t-8<self.arrays["raw"].shape[1]:
            self.put("raw",(layer-12,t-8),torch.stack((k[0,:,:576],v[0,:,:576])))


def merge_layer(raw,merged,layer):
    j=layer-12
    frames=raw.get("raw",j,torch.device("cuda"))
    for i,(k,v) in enumerate(frames.unbind()):
        for m in mem.BUDGETS:
            ck,cv,b,_=mem.cluster(k,v,m)
            for tag,y in (("keys",ck),("merge",cv),("bias",b)):
                merged.put(f"{tag}_{m}",(j,i),y)
    merged.flush()


def event(d,e,meta):
    from lingbot_map2.models.gcr_stream import load_model
    dataset=EVENTS[e]; rgb=images(d.BUNDLE,dataset,meta); n=len(rgb)
    directory=d.OUT.parent/"writer_tmp"/e
    model=load_model(d.WEIGHT,config=d.BUNDLE/"configs/base-streaming.json",device="cuda:0",compile=False,
                     depth=False,width=512,height=288,max_frames=n)
    def native(stage):
        store=RawCapture(directory,n,"w+",["raw"]); ids=np.full(n,-1,dtype=np.int32)
        p,stats=trajectory(model._native,rgb,"D",ids,capture=store)
        store.flush(); d.flush(directory/"raw.bin")
        stats["bytes"]=dict(payload=0,index=0,total=0)
        np.savez(stage/f"{e}_D.npz",poses=p,selection=ids)
        d.json_file(stage/f"{e}_D.json",stats)
    d.commit(f"{e}_D",native)
    with np.load(d.OUT/f"{e}_D.npz") as f:
        ids,keys=mem.retrieval(f["poses"])
    raw=Bank(directory,n,"c",["raw"])
    names=[f"{tag}_{m}" for m in mem.BUDGETS for tag in ("keys","merge","bias")]
    for name in names:
        if not (directory/(name+".bin")).exists(): Bank(directory,n,"w+",[name]).flush()
    merged=Bank(directory,n,"r+",names)
    for layer in range(12,24):
        def write(stage):
            start=time.monotonic()
            with mem.accurate(torch.device("cuda")):
                merge_layer(raw,merged,layer)
            for name in names: d.flush(directory/(name+".bin"))
            d.json_file(stage/f"{e}_writer{layer}.json",dict(layer=layer,seconds=time.monotonic()-start,
                         submaps=len(keys),source_frames=len(keys)*16,budgets=mem.BUDGETS))
            print(e,"sealed merge layer",layer,round(time.monotonic()-start,2),flush=True)
        d.commit(f"{e}_fit{layer}",write)
    del raw,merged
    for a in ARMS[1:]:
        def read(stage):
            privileged=a=="O"
            selected=ev.oracle_ids(dataset,meta) if privileged else ids
            bank=Bank(directory,n,"c",files_for(a))
            p,stats=trajectory(model._native,rgb,a,selected,bank=bank)
            payload=sum((directory/(name+".bin")).stat().st_size for name in files_for(a))
            stats.update(privileged=privileged,bytes=dict(payload=payload,index=keys.nbytes,total=payload+keys.nbytes))
            np.savez(stage/f"{e}_{a}.npz",poses=p,selection=selected)
            d.json_file(stage/f"{e}_{a}.json",stats)
        d.commit(f"{e}_{a}",read)
    del model; gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree(directory)


def main():
    import execute as d
    d.configure(); props=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and str(torch.__version__)=="2.8.0+cu128"
    d.STACK=dict(node=socket.gethostname(),gpu=props.name,device_uuid=str(props.uuid),torch=str(torch.__version__),
                 cuda=torch.version.cuda,job=os.environ["SLURM_JOB_ID"],partition=os.environ["SLURM_JOB_PARTITION"],
                 manifest=d.digest(d.BUNDLE/"SOURCE_BUNDLE.sha256"))
    print(d.STACK,flush=True)
    meta=json.loads((d.FIX/"s22_inputs.json").read_text())
    d.commit("unit_"+d.STACK["job"],d.unit)
    times=[]
    start=time.monotonic()
    for e,sessions in EVENTS.items():
        # A fresh allocation can resume at a completed event boundary, maintaining within-event pairing.
        if all((d.OUT/f"{e}_{a}.done.json").is_file() for a in ARMS):
            for a in ARMS:
                rec=json.loads((d.OUT/f"{e}_{a}.done.json").read_text())
                assert rec["stack"]["manifest"]==d.STACK["manifest"]
                for name,h in rec["files"].items(): assert d.digest(d.OUT/name)==h
            continue
        frames=sum(meta[s]["frames"] for s in sessions)
        if times and time.monotonic()-start+max(times)*frames+240>101*60:
            print("S22_CONTINUATION_REQUIRED",e,flush=True)
            return
        tic=time.monotonic(); print("BEGIN",e,sessions,frames,flush=True)
        event(d,e,meta); times.append((time.monotonic()-tic)/frames)
        print("COMPLETE",e,round(time.monotonic()-tic,2),flush=True)
    d.commit("report",lambda stage:ev.publish(d.OUT,stage,meta,d.STACK))


if __name__=="__main__":
    main()
