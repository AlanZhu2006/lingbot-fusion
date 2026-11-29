"""Independent causal reader rollouts with a common D-derived retired payload."""
import time
import numpy as np
import torch
from . import probe, stream
from .s21_memory import accurate, reader


class PlaceStream:
    def __init__(self, native, n, arm, bank=None, capture=None, held_bank=None):
        self.native, self.capacity, self.arm = native,n,arm
        self.bank,self.capture,self.held_bank = bank,capture,held_bank
        self.t,self.camera,self.pages=0,None,[]
        self.held=[]
        self.self_control=None

    @torch.inference_mode()
    def step(self, images, choice, held=False):
        t=self.t
        count,h,w=images.shape[1],*images.shape[-2:]
        assert count==(8 if t==0 else 1)
        if choice>=0:
            assert 8+16*(choice+1)-1 <= t-64
        agg=self.native.aggregator
        with torch.autocast(images.device.type,dtype=torch.bfloat16,enabled=images.is_cuda):
            tokens,spatial,temporal=agg.embed(images,t)
            length,dim=tokens.shape[-2:]
            for layer,block in enumerate(agg.global_blocks):
                local=agg.frame_blocks[layer](tokens.reshape(count,length,dim),pos=spatial).reshape(1,count,length,dim)
                packed,q,k,v=stream.attention_inputs(block,local,temporal)
                if t==0:
                    self.pages.append(stream.Pages(k,self.capacity,length-5,False))
                page=self.pages[layer]
                page.write(t,count,k,v)
                if t==0:
                    out=stream.fused(q,k,v)
                else:
                    lk,lv=page.read(stream.read_ranges(t,False),t)
                    if self.capture is not None and layer>=12:
                        self.capture.capture(layer,t,q,k,v,lk,lv)
                        if t==36 and layer==23:
                            with accurate(q.device):
                                qi=q[:,:,stream.sample_rows(h//16,w//16)]
                                from .s21_memory import fp32_read
                                _,lz=fp32_read(qi,lk,lv)
                                logits=qi.float() @ k[:,:,:576].float().transpose(-1,-2) / 8
                                grid=stream.sample_rows(h//16,w//16)[5:]
                                own=logits[:,:,range(5,21),grid]
                                self.self_control=dict(frame=36,layer=layer,
                                    same_patch_mass=(own-lz[:,:,5:]).exp().mean().item(),
                                    same_page_mass=(logits.logsumexp(-1)-lz).exp().mean().item())
                    if self.arm=="D" or layer<12 or choice<0:
                        out=stream.fused(q,lk,lv)
                    else:
                        live=stream.partial(q,lk,lv)
                        memory=self.bank.memory(self.arm,layer,choice,q.device)
                        out=reader(q,live,memory)
                        if held and self.held_bank is not None:
                            rows=stream.sample_rows(h//16,w//16)
                            with accurate(q.device):
                                sub=q[:,:,rows]
                                part=(live[0][:,:,rows],live[1][:,:,rows])
                                raw=out[:,:,rows].float()
                                _,raw_lz=stream.partial(sub,memory[0],memory[1])
                                entire=torch.logaddexp(raw_lz,part[1])
                                raw_mass=(raw_lz-entire).exp()
                                for m in (72,18):
                                    for name in ("merge","ttt"):
                                        a=f"R-{name}{m}"
                                        mem=self.held_bank.memory(a,layer,choice,q.device)
                                        old=stream.partial(sub,mem[0],mem[1],mem[2])
                                        combined,combined_lz=stream.merge(part,old)
                                        value=combined.to(sub.dtype).float()
                                        # Raw and compressed use identical held-out queries and live contribution.
                                        d=(value-raw).norm(dim=-1)[0]
                                        self.held.append(dict(t=t,layer=layer,arm=a,submap=int(choice),
                                            raw_page_mass=float(raw_mass.mean()),
                                            memory_log_partition_mae=float((old[1]-raw_lz).abs().mean()),
                                            combined_log_partition_mae=float((combined_lz-entire).abs().mean()),
                                            camera_l2=float(d[:,0].mean()),register_l2=float(d[:,1:5].mean()),
                                            patch_grid_l2=float(d[:,5:].mean())))
                    del lk,lv
                tokens=stream.unpack_tokens(stream.finish_global(block,packed,out[0].transpose(0,1)),count,length,5)
        with torch.autocast(images.device.type,enabled=False):
            poses,self.camera=self.native.camera_head(torch.cat((local,tokens),dim=-1).float(),self.camera)
        self.t+=count
        return stream.decode_predictions({"pose_enc":poses},(h,w),output_device="cpu")["poses_c2w"]


def trajectory(native,frames,arm,choices,bank=None,capture=None,held_bank=None):
    s=PlaceStream(native,len(frames),arm,bank,capture,held_bank)
    p=[]
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start=time.monotonic()
    for t in [0,*range(8,len(frames))]:
        image=torch.cat([probe.tensor(x) for x in frames[:8]],dim=1) if t==0 else probe.tensor(frames[t])
        p.append(s.step(image,int(choices[t]),held=(t==300 if len(frames)==352 else t==285)))
        if t in (0,87,221,300,len(frames)-1):
            print(arm,t,round(time.monotonic()-start,2),flush=True)
    torch.cuda.synchronize()
    elapsed=time.monotonic()-start
    poses=np.concatenate(p)
    assert poses.shape==(len(frames),4,4) and np.isfinite(poses).all()
    return poses,dict(arm=arm,frames=len(frames),elapsed_s=elapsed,ms_per_frame=elapsed*1000/len(frames),
        peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),heldout=s.held,self_query_control=s.self_control)
