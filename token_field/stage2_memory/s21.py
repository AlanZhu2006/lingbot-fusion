"""NYU Torch S2-1 experiment entry point."""
import gc
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
import time
import numpy as np
import torch

from . import s21_checks, s21_eval as ev, s21_memory as mem
from .s21_store import Bank, build_layer, files_for
from .s21_stream import trajectory


def run(d,ds):
    from lingbot_map2.models.gcr_stream import load_model
    directory=d.OUT.parent/"writer_tmp"/ds
    frames=d.unpack(ds)
    n=len(frames)
    model=load_model(d.WEIGHT,config=d.BUNDLE/"configs/base-streaming.json",device="cuda:0",
                     compile=False,depth=False,width=512,height=288,max_frames=n)
    trace_names=["raw","queries","outputs","lse"]
    names=[f"{kind}_{m}" for m in mem.BUDGETS for kind in ("keys","bias","merge","ttt")]
    def native(stage):
        bank=Bank(directory,n,"w+",trace_names)
        ids=np.full(n,-1,dtype=np.int32)
        p,stats=trajectory(model._native,frames,"D",ids,capture=bank)
        bank.flush()
        for name in trace_names: d.flush(directory/(name+".bin"))
        stats["bytes"]=dict(payload=0,index=0,total=0)
        stats["timing_scope"]="Includes writing common D teacher traces."
        np.savez(stage/f"{ds}_D.npz",poses=p,selection=ids)
        d.json_file(stage/f"{ds}_D.json",stats)
    d.commit(ds+"_D",native)
    with np.load(d.OUT/f"{ds}_D.npz") as f: ids,keys=mem.retrieval(f["poses"])
    oids,okeys=ev.oracle(ds,d.FIX)
    for name,cs in (("index",keys),("oracle_index",okeys)):
        cs.astype("<f8").tofile(directory/(name+".bin"))
    if not d.completed(ds+"_writer"):
        source=Bank(directory,n,"c",trace_names)
        # A completed layer marker follows fsync of all eight component images. A requeued
        # writer overwrites only unfinished layers; one native stream is shared by all readers.
        for name in names:
            if not (directory/(name+".bin")).exists():
                Bank(directory,n,"w+",[name]).flush()
        target=Bank(directory,n,"r+",names)
        for layer in range(12,24):
            def part(stage):
                torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                t=time.monotonic()
                with mem.accurate(torch.device("cuda")):
                    metrics=build_layer(source,target,layer,torch.device("cuda"))
                for name in names: d.flush(directory/(name+".bin"))
                d.json_file(stage/f"{ds}_layer{layer}.json",dict(pages=metrics,layer=layer,
                     elapsed_s=time.monotonic()-t,peak_allocated=torch.cuda.max_memory_allocated()))
            d.commit(f"{ds}_fit{layer}",part)
        del source,target
        def write_meta(stage):
            sizes={p.stem:p.stat().st_size for p in directory.glob("*.bin")}
            rec=[json.loads((d.OUT/f"{ds}_layer{i}.json").read_text()) for i in range(12,24)]
            d.json_file(stage/f"{ds}_writer.json",dict(all_file_lengths=sizes,temporary_teacher_bytes=sum(sizes[x] for x in trace_names[1:]),
                        serialized_solver_statistics=0,rows_per_head_per_source=63*581,trained_source_pages=16*len(keys),
                        scratch_peak_file_bytes=sum(sizes.values()),peak_allocated_during_fit=max(r["peak_allocated"] for r in rec),
                        fit_seconds=sum(r["elapsed_s"] for r in rec),precision="FP32 design and rank cutoff; FP64 Gram and RHS"))
        d.commit(ds+"_writer",write_meta)
    for arm in ev.ARMS[1:]:
        def read(stage):
            payload=files_for(arm)
            bank=Bank(directory,n,"c",payload)
            hb=Bank(directory,n,"c",names) if arm=="R" else None
            choices=oids if arm=="O" else ids
            p,stats=trajectory(model._native,frames,arm,choices,bank=bank,held_bank=hb)
            size=sum((directory/(name+".bin")).stat().st_size for name in payload)
            idx=(directory/("oracle_index.bin" if arm=="O" else "index.bin")).stat().st_size
            stats["bytes"]=dict(payload=size,index=idx,total=size+idx,per_active_submap=size//len(keys))
            stats["privileged"]=arm=="O"
            np.savez(stage/f"{ds}_{arm}.npz",poses=p,selection=choices)
            d.json_file(stage/f"{ds}_{arm}.json",stats)
        d.commit(f"{ds}_{arm}",read)
    del model; gc.collect(); torch.cuda.empty_cache()


def main():
    import execute as d
    d.configure()
    props=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1 and str(torch.__version__)=="2.8.0+cu128"
    d.STACK=dict(node=socket.gethostname(),gpu=props.name,device_uuid=str(props.uuid),torch=str(torch.__version__),
                 cuda=torch.version.cuda,job=os.environ["SLURM_JOB_ID"],partition=os.environ["SLURM_JOB_PARTITION"],
                 manifest=d.digest(d.BUNDLE/"SOURCE_BUNDLE.sha256"))
    print(d.STACK,flush=True)
    def tests(stage):
        d.unit(stage)
        d.json_file(stage/"s21_checks.json",s21_checks.checks("cuda"))
    d.commit("unit",tests)
    for ds in ("oq01","hilti"):
        if not all(d.completed(f"{ds}_{arm}") for arm in ev.ARMS):
            run(d,ds)
        # Files from this invocation only. Completed trajectories and all byte manifests remain.
        work=d.OUT.parent/"writer_tmp"/ds
        if work.exists(): shutil.rmtree(work)
    def report(stage):
        with tempfile.TemporaryDirectory(dir=d.TMP) as td:
            w=Path(td)
            for p in d.OUT.iterdir():
                if p.is_file() and p.suffix in (".json",".npz") and not p.name.startswith("s21_report"):
                    (w/p.name).symlink_to(p)
            ev.build(w,d.FIX,d.STACK)
            for name in ("s21_report.json","s21_summary.md","oq01_retrieval.json","hilti_retrieval.json"):
                shutil.copyfile(w/name,stage/name)
    d.commit("report",report)


if __name__=="__main__":
    main()
