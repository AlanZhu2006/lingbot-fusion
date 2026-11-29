"""Full-route dev dependence observer on an unmodified D2 solve and map."""
import sys
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.linalg import solve_triangular,qr
from dev_common import PA,guard,save,configure,Trace,replay,field,eg,vg
from dev_stats import stats
from token_field.stage0_implicit.scalar_field import _pack

def prior_root(graph,fresh,nodes):
    old=(graph.imu_sd,getattr(graph,"lidar_sd",None),graph.visual_sd)
    kin,bias,graph.lidar_sd,graph.visual_sd=np.sqrt(graph.online.scale)
    graph.imu_sd=np.repeat([kin,bias],[9,6])
    factors=[f for f in graph.factors if f not in fresh]
    graph.set_weights(factors)
    keys=list(dict.fromkeys(k for f in factors for k in f.keys))
    A=eg.assemble(factors,keys,graph.X)[0][:,:-1]
    norms=np.linalg.norm(A,axis=0)
    R,piv=qr(A/norms,mode="r",pivoting=True,check_finite=False)
    sl=dict(zip(keys,eg.slices([graph.X[k] for k in keys])))
    E=np.zeros((6*len(nodes),len(norms)))
    for i,k in enumerate(nodes):
        if not graph.X[k].fixed_pose:
            j=sl[k].start
            E[6*i:6*i+6,j:j+6]=np.eye(6)
    proj=solve_triangular(R[:len(norms)].T,(E/norms)[:,piv].T,lower=True,check_finite=False)
    cov=proj.T@proj
    v,Q=np.linalg.eigh(cov)
    assert min(v)>=-1e-9*max(v)
    graph.imu_sd,graph.lidar_sd,graph.visual_sd=old
    return dict(zip(nodes,np.split(Q*np.sqrt(np.maximum(v,0)),len(nodes))))

def measure(graph,prior,pieces,sd,root):
    sets=[]; offset=0
    spin_origin=graph.X[graph.nav].p
    for a,b,u,q,lever,meta in pieces:
        na,nb=graph.X[a],graph.X[b]
        rows,ass=field.firing_rows(prior,na,nb,u,q,lever)
        ix,g,c,n,scale=ass
        if not len(ix):continue
        cnt=np.bincount(g); _,first=np.unique(g,return_index=True)
        std=1/(scale*cnt)
        cell=field.cell_sum(rows,g,scale/sd)
        y,o=field.firing_geometry(na,nb,u[ix],q[ix],lever)
        r=rows[:,-1]
        rz=r/(sd*np.sqrt(std[g]**2+.05**2*(1-1/cnt[g])))
        unit=(y-o)/np.linalg.norm(y-o,axis=1)[:,None]
        rigid=field.cell_sum(np.column_stack((np.cross(y-spin_origin,n[g]),n[g])),g,scale/sd)
        az,range_m,ring=meta.T
        incidence=np.abs(np.einsum("ij,ij->i",unit,n[g]))[first]
        U=None if root is None else cell[:,:6]@root[a]+cell[:,6:12]@root[b]
        sets.append((c,cell[:,-1],rz,g+offset,r,rigid,_pack(np.floor(c/.2).astype(np.int64)),az[ix[first]],range_m[ix[first]],ring[ix[first]].astype(int),incidence,U))
        offset+=len(c)
    return tuple(np.concatenate(v) if v[0] is not None else None for v in zip(*sets))

def run(session):
    path,d=configure(session,64)
    trace=Trace(path)
    orig=replay.SpinSource
    state={}; history=defaultdict(dict); batch=defaultdict(list)
    class Source(orig):
        def sample(self,spin):
            ts,q=super().sample(spin)
            if spin>=2:
                z=self.reader.read_spin(spin,rings=64)
                n=len(z["t"])
                low=np.sort(np.random.default_rng(spin).choice(n,min(1536,n),replace=False))
                assert np.array_equal(z["t"][low],ts)
                remaining=np.setdiff1d(np.arange(n),low,assume_unique=True)
                plus=np.random.default_rng([35,spin]).choice(remaining,min(6144-len(low),len(remaining)),replace=False)
                full=np.sort(np.r_[low,plus])
                events=state["events"]; end=np.searchsorted(events,self.reader.index[spin,1])
                start=np.searchsorted(events,self.reader.index[spin-1,1])
                state["pieces"]={}
                for budget,idx in [(1536,low),(6144,full)]:
                    t=z["t"][idx]; points=z["pts"][idx]
                    xyz=points@self.il[:3,:3].T+self.il[:3,3]
                    meta=np.column_stack([np.arctan2(points[:,1],points[:,0]),z["range"][idx],z["ring"][idx]])
                    pieces=[]
                    for a in range(start,end):
                        mask=(t<=events[a+1]) & ((t>=events[a]) if a==start else (t>events[a]))
                        if mask.any():
                            u=(t[mask]-events[a])/(events[a+1]-events[a])
                            pieces.append((a,a+1,u,xyz[mask],self.il[:3,3],meta[mask]))
                    assert sum(len(v[2]) for v in pieces)==len(idx)
                    state["pieces"][budget]=pieces
                state["spin"]=spin
            else:
                state["events"]=np.unique(np.r_[self.reader.index[0,0],self.reader.index[:,1],d["t"]])
            return ts,q
    class Observer(vg.VarianceGraph):
        def __init__(self,*args):
            super().__init__(*args,path=trace)
            self.new=[]
        def laser(self,*args):
            super().laser(*args);self.new.append(self.factors[-1])
        def optimize(self,spin_only=False):
            fresh,self.new=self.new,[]
            if not fresh:return super().optimize(spin_only)
            guard()
            spin=state["spin"]; low=state["pieces"][1536]
            assert len(low)==len(fresh)
            for f,p in zip(fresh,low):
                assert tuple(p[:2])==f.keys and np.array_equal(p[2],f.u) and np.array_equal(p[3],f.q)
            nodes=sorted({k for p in state["pieces"][6144] for k in p[:2]})
            root=prior_root(self,fresh,nodes)
            sd=np.sqrt(self.online.scale[2]); prior=fresh[0].prior
            for phase in ("pre","post"):
                if phase=="post":super().optimize(spin_only)
                for budget,pieces in state["pieces"].items():
                    group=f"{phase}_{budget}"
                    obs=measure(self,prior,pieces,sd,root if phase=="pre" else None)
                    rec=stats(spin,obs,history[group])
                    for key,value in rec.items():batch[group+"_"+key].append(value)
            batch["spin"].append(spin)
            if len(batch["spin"])>=64: flush()
    def flush():
        if not batch["spin"]:return
        spin=batch["spin"][-1]
        guard()
        name=PA/f"dev_{session}_through_{spin:04}.npz"
        with name.open("xb") as f:np.savez_compressed(f,**{k:np.asarray(v) for k,v in batch.items()})
        batch.clear()
        print("dev",session,"spin",spin,"verified solves",trace.count,flush=True)
    replay.SpinSource=Source;replay.EventGraphMAP=Observer
    result,summary=replay.replay("oq01",1,64,inputs=d)
    trace.complete();flush()
    with np.load(path) as ref:
        for k in ("live","map","spin_body_R_flat_p","imu_whitened"):
            np.testing.assert_array_equal(ref[k],result[k])
    save(PA/f"dev_{session}_verification.json",dict(study="dev",session=session,solves=trace.count,spins=summary["spins"],archived_arrays_identical=True))
if __name__=="__main__":run(sys.argv[1])
