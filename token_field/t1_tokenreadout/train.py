"""Six matched optimizations and one scene-balanced common checkpoint selection."""
import hashlib
import time
import resource
import numpy as np
import torch
from torch.nn import functional as F
from .common import OUT,TRAIN,VAL,SEEDS,ARMS,SEED,load,save_json,budget,digest,verify_prereg
from .model import MLP

def data(scene, records, selection):
    entries=[r for r in records if r['scene']==scene]
    sizes=np.array([r['kept'] for r in entries])
    n=int(sizes.sum())
    assert n>0
    selected=(np.sort(np.random.default_rng(SEED).choice(n,min(n,32768),replace=False))
              if selection else np.arange(n))
    array=np.empty((len(selected),206),dtype='f4')
    start=0
    for r,count in zip(entries,sizes):
        low,high=selected.searchsorted([start,start+count])
        if high>low:
            chunk=np.load(OUT/'disjoint_rows'/f"{r['clip']}_{r['rings']}.npy",mmap_mode='r')
            array[low:high]=chunk[selected[low:high]-start]
        start+=count
    return torch.from_numpy(array).to('cuda:0')

def loss(model,rows,arm):
    inp=rows[:,77:141] if arm=='T' else rows[:,141:205] if arm=='S' else torch.zeros_like(rows[:,77:141])
    return F.smooth_l1_loss(model(rows[:,:77],inp),rows[:,205],beta=.05)

def main():
    verify_prereg(); budget()
    start=time.time()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    rec=load(OUT/'rows.json')['charts']
    train=[data(s,rec,False) for s in TRAIN]
    val=[data(s,rec,True) for s in VAL]
    assert sorted(set(r['scene'] for r in rec))==sorted(TRAIN+VAL)
    folder=OUT/'checkpoints'; folder.mkdir()
    total_steps=2048
    selection_steps=np.arange(256,total_steps+1,256)
    logs={}; matrix=[]; starts={}
    for seed in SEEDS:
        for arm in ARMS:
            budget()
            torch.manual_seed(seed)
            model=MLP()
            starts[f'{seed}_{arm}']=hashlib.sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
            model=model.cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.001,betas=(.9,.999),eps=1e-8,weight_decay=.0001)
            gen=torch.Generator(device='cuda').manual_seed(seed)
            history=[]; train_loss=0.
            for step in range(1,total_steps+1):
                batch=torch.cat([s[torch.randint(len(s),(256,),generator=gen,device='cuda')] for s in train])
                opt.zero_grad(set_to_none=True)
                value=loss(model,batch,arm)
                value.backward()
                opt.step()
                train_loss+=float(value.detach())
                if step%256: continue
                with torch.inference_mode():
                    scene_loss=[sum(float(loss(model,x,arm))*len(x) for x in s.split(4096))/len(s) for s in val]
                assert np.isfinite(scene_loss).all() and np.isfinite(train_loss)
                history.append(dict(step=step,train_mean=train_loss/256,selection_scenes=dict(zip(VAL,scene_loss)),
                                    selection_mean=float(np.mean(scene_loss))))
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},folder/f'{seed}_{arm}_{step}.pt')
                train_loss=0.
            label=f'{seed}_{arm}'
            matrix.append([r['selection_mean'] for r in history])
            logs[label]=history
            save_json(OUT/'training_histories.json',logs)
            print('trained',seed,arm,total_steps,flush=True)
    for seed in SEEDS: assert len({starts[f'{seed}_{a}'] for a in ARMS})==1
    curve=np.mean(matrix,axis=0)
    chosen=int(selection_steps[np.argmin(curve)])
    selected={f'{seed}_{a}':f'checkpoints/{seed}_{a}_{chosen}.pt' for seed in SEEDS for a in ARMS}
    budget()
    finish=time.time()
    save_json(OUT/'model_freeze.json',dict(selected_step=chosen,steps=total_steps,
        selected=selected,sha256={k:digest(OUT/v) for k,v in selected.items()},selection_mean=curve.tolist(),
        checkpoint_steps=selection_steps.tolist(),init_sha256=starts,parameters=sum(p.numel() for p in model.parameters()),
        fit_train_rows=dict(zip(TRAIN,map(len,train))),selection_rows=dict(zip(VAL,map(len,val))),
        prereg_sha256=digest(OUT/'preregistration.md'),projection_sha256=digest(OUT/'projection.npy'),
        optimizer_wall_s=finish-start,total_training_wall_s=finish-load(OUT/'training_clock.json')['start_unix'],
        freeze_unix=finish,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_gpu_reserved_bytes=torch.cuda.max_memory_reserved(),peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024))
    print('frozen common step',chosen,flush=True)
if __name__=='__main__':
    main()
