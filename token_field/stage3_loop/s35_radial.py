"""Causal dev radial residual calibration, with candidate scans withheld."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lidar_corr"))
from dev_common import PB,Trace,configure,field,replay,vg,guard,save
from token_field.stage3_loop.verify_inputs import candidates
from token_field.stage3_loop.verify_field import RayField
from scipy.special import ndtri
import numpy as np

class Cast(RayField):
    def cast_rays(self,origins,dirs,*,r_min=.7,r_max=30.):
        o,d=(np.ascontiguousarray(x,dtype=float) for x in (origins,dirs))
        f=self.native
        keys=np.fromiter(f._tiles,np.int64); ids=np.fromiter(f._tiles.values(),np.int64)
        slabs=np.array([a.ctypes.data for a in f._slabs],dtype=np.uintp)
        out=np.full(len(d),np.nan)
        self._cast(len(d),o.ctypes.data,d.ctypes.data,f.h,r_min,r_max,len(keys),keys.ctypes.data,ids.ctypes.data,slabs.ctypes.data,out.ctypes.data,3)
        return out

def run(session,ring):
    path,d=configure(session,ring)
    with np.load(path) as z:t,ts=z["t"],z["spin_end"]
    rows=candidates(ring)
    index=lambda frame:int(np.searchsorted(ts,t[frame],side="right")-1)
    need={index(x["query"]) for x in rows if x["query_session"]==session}
    omit=need|{index(x["old"]) for x in rows if x["old_session"]==session}
    last=max(need)
    trace=Trace(path); residual=[]; spins=[]; observations={};state={}
    class Source(replay.SpinSource):
        def sample(self,s):
            state["spin"]=s
            return super().sample(s)
    replay.SpinSource=Source
    class Finished(Exception):pass
    class Graph(vg.VarianceGraph):
        def __init__(self,*a):
            super().__init__(*a,path=trace);self.fresh=[]
            self.caster=Cast(self.field)
        def laser(self,*a):
            super().laser(*a);self.fresh.append(self.factors[-1])
        def optimize(self,spin_only=False):
            factors,self.fresh=self.fresh,[]
            if factors:
                guard()
                spin=state["spin"]
                if spin in need:
                    e=np.concatenate(residual)
                    observations[str(spin)]=dict(dev_sigma_rho_m=float(np.median(np.abs(e))/ndtri(.75)),dev_prior_crossings=len(e),dev_prior_spins=len(spins),dev_latest_spin=spins[-1],dev_signed_median_m=float(np.median(e)))
                    assert spins[-1]<spin
                if spin not in omit:
                    n=sum(len(f.q) for f in factors)
                    ids=np.sort(np.random.default_rng([35,spin,ring]).choice(n,min(64,n),replace=False))
                    j=0;os=[];ds=[];rs=[]
                    for f in factors:
                        ix=ids[(ids>=j)&(ids<j+len(f.q))]-j;j+=len(f.q)
                        if not len(ix):continue
                        a,b=[self.X[k] for k in f.keys]
                        y,o=field.firing_geometry(a,b,f.u[ix],f.q[ix],f.lever)
                        delta=y-o;rho=np.linalg.norm(delta,axis=1)
                        os.append(o);ds.append(delta/rho[:,None]);rs.append(rho)
                    o,d,r=map(np.concatenate,(os,ds,rs))
                    pred=self.caster.cast_rays(o,d)
                    if spin==2 or spin%512==0:
                        np.testing.assert_array_equal(self.field.cast_rays(o[:3],d[:3]),pred[:3])
                    e=r-pred
                    if np.any(np.isfinite(e)):
                        residual.append(e[np.isfinite(e)]);spins.append(spin)
                    if spin%512==0: print("dev radial",session,ring,spin,flush=True)
                if spin==last:raise Finished
            return super().optimize(spin_only)
    replay.EventGraphMAP=Graph
    try:replay.replay("oq01",1,ring,inputs=d)
    except Finished:pass
    assert set(map(int,observations))==need and not set(spins)&omit
    save(PB/f"dev_radial_{session}_{ring}.json",dict(study="dev",session=session,dev_rings=ring,dev_verified_solves=trace.count,
        dev_excluded_spins=sorted(omit),dev_calibration_spins=spins,dev_queries=observations))
if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]))
