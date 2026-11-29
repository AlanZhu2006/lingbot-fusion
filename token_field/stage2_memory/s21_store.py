"""Binary fixed-shape memory images and resident-view training traces for S2-1."""
from pathlib import Path
import time
import numpy as np
import torch
from . import s21_memory as mem


def spec(name, n):
    pages = mem.BLOCK * mem.eligible(n-1)
    if name == "raw":
        return np.uint16, (12, pages, 2, 16, 576, 64)
    if name in ("queries", "outputs", "lse"):
        shape = (12, n, 16, 581)
        return (np.float32, shape) if name=="lse" else (
            np.uint16 if name=="queries" else np.float32, shape+(64,))
    kind, ms = name.split("_")
    shape = (12, pages, 16, int(ms))
    return (np.float32, shape) if kind=="bias" else (np.uint16, shape+(64,))


class Bank:
    def __init__(self, directory, n, mode, names):
        self.directory, self.n = Path(directory), n
        self.arrays = {}
        self.directory.mkdir(parents=True, exist_ok=True)
        for name in names:
            dtype, shape = spec(name, n)
            self.arrays[name] = np.memmap(self.directory / (name+".bin"), mode=mode, dtype=dtype, shape=shape)

    def put(self, name, index, tensor):
        a = self.arrays[name]
        value = tensor.detach().contiguous()
        if a.dtype == np.uint16:
            value = value.to(torch.bfloat16).view(torch.uint16)
        a[index] = value.cpu().numpy()

    def get(self, name, index, device):
        # Maps opened copy-on-write are writable to PyTorch without changing the file.
        x = torch.from_numpy(self.arrays[name][index])
        if x.dtype == torch.uint16:
            x = x.view(torch.bfloat16)
        return x.to(device)

    def flush(self):
        for a in self.arrays.values():
            a.flush()

    def capture(self, layer, t, q, k, v, live_k, live_v):
        j = layer-12
        if t >= 8 and t-8 < self.arrays["raw"].shape[1]:
            self.put("raw", (j,t-8), torch.stack([k[0,:,:576],v[0,:,:576]]))
        if t <= 8:
            return
        with mem.accurate(q.device):
            o, z = mem.fp32_read(q, live_k, live_v)
        for name, x in (("queries",q),("outputs",o),("lse",z)):
            self.put(name, (j,t), x[0])

    def memory(self, arm, layer, submap, device):
        j = layer-12
        sl = slice(submap*16, (submap+1)*16)
        if arm in ("R","O"):
            kv = self.get("raw", (j,sl),device).permute(1,2,0,3,4).reshape(2,16,-1,64)
            return kv[0:1], kv[1:2], None
        variant, m = arm[2:-2], int(arm[-2:])
        k, v = [self.get(f"{name}_{m}", (j,sl), device).transpose(0,1).reshape(1,16,-1,64)
                for name in ("keys", "merge" if variant=="merge" else "ttt")]
        b = self.get(f"bias_{m}",(j,sl),device).transpose(0,1).reshape(1,16,1,-1)
        return k, v, b


def files_for(arm):
    if arm == "D":
        return []
    if arm in ("R", "O"):
        return ["raw"]
    m = arm[-2:]
    return ["keys_"+m, "bias_"+m, ("merge_" if "merge" in arm else "ttt_")+m]


def build_layer(source, target, layer, device):
    j = layer-12
    q, o, z = [source.get(name,j,device) for name in ("queries","outputs","lse")]
    raw = source.get("raw",j,device)
    stats = []
    ts = time.monotonic()
    for i in range(raw.shape[0]):
        frame = i+8
        k,v = raw[i]
        state = {}
        for m in mem.BUDGETS:
            ck,cv,b,steps = mem.cluster(k,v,m)
            g = torch.zeros(16,m,m,device=device,dtype=torch.float64)
            h = torch.zeros(16,m,64,device=device,dtype=torch.float64)
            state[m] = (ck,cv,b,steps,g,h)
        # Chunk only for bounded scratch. Exactly frames f+1,...,f+63 and all packed rows.
        for t in range(frame+1,frame+64,16):
            sl = slice(t,min(t+16,frame+64))
            qq,oo = [a[sl].transpose(0,1).reshape(16,-1,64) for a in (q,o)]
            zz = z[sl].transpose(0,1).reshape(16,-1)
            po,pz = mem.fp32_read(qq[None],k[None],v[None])
            for m,(ck,cv,b,steps,g,h) in state.items():
                x,y = mem.residual_rows(oo,zz,po[0],pz[0],qq,ck,cv,b)
                xd = x.double()
                g.baddbmm_(xd.transpose(1,2),xd)
                h.baddbmm_(xd.transpose(1,2),y.double())
        for m,(ck,cv,b,steps,g,h) in state.items():
            delta,ranks = mem.solve_products(g,h,63*581)
            vt = mem.corrected(cv,delta)
            if not torch.isfinite(vt).all():
                raise ValueError(f"Non-finite value write at {frame} layer {layer}")
            for name,x in (("keys",ck),("bias",b),("merge",cv),("ttt",vt)):
                target.put(f"{name}_{m}",(j,i),x)
            stats.append(dict(frame=frame,budget=m,rank=ranks.tolist(),lloyd=steps))
        if i%64==0:
            print("writer",layer,"page",frame,"elapsed",round(time.monotonic()-ts,2),flush=True)
    target.flush()
    return stats
