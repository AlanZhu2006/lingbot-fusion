"""S3-0 inference from frozen frame addresses and RGB. No reference-pose access."""
import json
import time
import tarfile
import cv2
import numpy as np
import torch
from .s30_io import OUT,BUNDLE,MODEL,read,write,sha
from .s22_inputs import decode
from .stream import Stream
from .probe import tensor


class Images:
    def __init__(self):
        self.tar={k:tarfile.open(BUNDLE/f"{k}_rgb.tar") for k in ("hilti","Dec1","Dec2","oq01")}
        self.meta=read(BUNDLE/"fixtures/s22_inputs.json")

    def get(self,s,i):
        source={"Jun":"hilti","Jul":"hilti","OQ01":"oq01"}.get(s,s)
        i=i+(self.meta["Jun"]["frames"] if s=="Jul" else 0)
        return decode(self.tar[source],f"{i:04d}.png")


def schedule(queries):
    clips={}; rows=[]; geometry={}
    def index(frames):
        return clips.setdefault(tuple(frames),f"c{len(clips):04d}")
    for q in queries:
        a,b=q["old_session"],q["query_session"]
        ref=q["refs"]
        curr=[(b,i) for i in range(q["t"]-3,q["t"]+1)]
        if ref is None: continue
        def add(name,ids,seq):
            old=[(a,i) for i in ids]
            rows.append(dict(id=q["id"],arm=name,clip=index(seq),
                             slots=[seq.index(x) for x in old+[curr[-1]]],refs=ids))
        def old_record(ids):
            if a=="OQ01": return
            if ids[1]-ids[0]==1:
                frames=list(range(ids[-1]-7,ids[-1]+1))
            else:
                frames=list(range(ids[0],ids[0]+16,2))
            geometry[(a,tuple(ids))]=frames
        old_record(ref)
        old=[(a,i) for i in ref]
        add("joint",ref,old+curr)
        if q["control"]:
            eight=[(a,ref[0]+i) for i in range(0,16,2)]
            add("native",ref,eight+curr)
            add("swap",ref,curr+old)
            wrong=[q["wrong_start"]+i for i in (0,4,8,12)]
            old_record(wrong)
            add("wrong",wrong,[(a,i) for i in wrong]+curr)
    return dict(clips=[dict(key=k,frames=list(frames)) for frames,k in clips.items()],
                rows=rows,geometry=[dict(key=f"g{i:03d}",session=s,refs=list(refs),frames=frames)
                                    for i,((s,refs),frames) in enumerate(geometry.items())])


def run():
    from lingbot_map2.models.gcr_stream import load_model
    from token_field.stage0_lingbot_v2.sdpa_stream import SDPACausalStream
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    cv2.setRNGSeed(1124)
    assert (OUT/"diagnosis_cpu.json").exists()
    plan=schedule(read(OUT/"queries.json"))
    write(OUT/"schedule.json",plan)
    started=time.monotonic()
    im=Images()
    model=load_model(MODEL,config=BUNDLE/"configs/base-streaming.json",device="cuda:0",compile=False,
                     depth=True,width=512,height=288,max_frames=1024)
    native=model._native
    def clip(frames):
        s=Stream(native,"D",len(frames),len(frames),(0,0))
        stack=[tensor(im.get(a,i)) for a,i in frames[:8]]
        result=[s.step(torch.cat(stack,dim=1))]
        for a,i in frames[8:]:
            result.append(s.step(tensor(im.get(a,i))))
        return np.concatenate(result)

    clip([("Jun",i) for i in range(13,22)])  # one disposable warmup with a causal arrival
    torch.cuda.synchronize()
    jobs=plan["clips"]
    # Stratify the timed, retained predictions across events and native/swap lengths.
    twelve=[i for i,j in enumerate(jobs) if len(j["frames"])==12]
    eight=[i for i,j in enumerate(jobs) if len(j["frames"])==8]
    first=[twelve[i] for i in np.rint(np.linspace(0,len(twelve)-1,3)).astype(int)]
    first.extend(eight[i] for i in np.rint(np.linspace(0,len(eight)-1,7)).astype(int))
    rest=[i for i in range(len(jobs)) if i not in first]
    times=[]; data={}
    (OUT/"clips").mkdir(); (OUT/"geometry").mkdir()
    for j,idx in enumerate(first+rest):
        job=jobs[idx]; tick=time.monotonic()
        p=clip(job["frames"]); torch.cuda.synchronize()
        times.append(time.monotonic()-tick)
        assert p.shape==(len(job["frames"]),4,4) and np.isfinite(p).all()
        path=OUT/"clips"/(job["key"]+".npy")
        with path.open("xb") as f: np.save(f,p)
        if j==9:
            data=dict(ids=[jobs[i]["key"] for i in first],seconds=times.copy(),
                      frames=sum(len(jobs[i]["frames"]) for i in first),sum_s=sum(times))
            write(OUT/"ten_clip_timing.json",data)
            print("ten timed, retained clips",data,flush=True)
        if (j+1)%50==0: print("clips",j+1,len(jobs),round(time.monotonic()-started,1),flush=True)
    for rec in plan["geometry"]:
        s=SDPACausalStream(native,scale_frames=8,window=64,export_layer11=False)
        for i in rec["frames"]:
            res=s.step(tensor(im.get(rec["session"],i)),depth=True)
        slots=[rec["frames"].index(i) for i in rec["refs"]]
        d=res["depth"][slots[-1]].squeeze()
        assert d.shape==(288,512)
        with (OUT/"geometry"/(rec["key"]+".npz")).open("xb") as f:
            np.savez_compressed(f,depth=d,poses=res["poses_c2w"][slots])
    cold_times={}
    for b in ("Jul","Dec1","Dec2"):
        n=im.meta[b]["frames"]; tick=time.monotonic()
        pp=clip([(b,i) for i in range(n)])
        assert pp.shape==(n,4,4) and np.isfinite(pp).all()
        with (OUT/f"cold_{b}.npy").open("xb") as f: np.save(f,pp)
        cold_times[b]=time.monotonic()-tick
        print("cold",b,n,round(cold_times[b],2),flush=True)
    torch.cuda.synchronize()
    write(OUT/"gpu.json",dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,cuda=torch.version.cuda,
          elapsed_s=time.monotonic()-started,wall_cap_s=5400,warmups=1,clips=len(jobs),clip_seconds=times,
          order=[jobs[i]["key"] for i in first+rest],cold_seconds=cold_times,geometry_passes=len(plan["geometry"]),
          peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
          query_hash=sha(OUT/"queries.json"),stack=model.metadata))
    print("GPU complete",flush=True)

if __name__=="__main__":
    run()
