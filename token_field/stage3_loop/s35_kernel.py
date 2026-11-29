"""Exact dev likelihood on the native grid, with a bounded-memory acceleration."""
import ctypes as ct
import numpy as np
from dev_common import PB
from s35_radial import Cast
from token_field.stage3_loop.s32_pgo import exp6

class Grid:
    def __init__(self,native,T,origins):
        self.native=native
        self.original=Cast(native)
        self.lib=ct.CDLL(str(PB/"dev_cast.so"))
        p=ct.c_void_p
        self.lib.dev_grid.argtypes=[p,ct.c_int,ct.c_double,ct.c_int,p,p,p]
        self.lib.dev_grid.restype=p
        self.lib.dev_cast.argtypes=[p,ct.c_int,p,p,p,p,p]
        self.lib.dev_cast.restype=ct.c_int
        self.lib.dev_release.argtypes=[p]
        self.lib.dev_release.restype=None
        self.ptr=None
        o=origins@T[:3,:3].T+T[:3,3]
        low=(np.floor((o.min(0)-33.)/(8*native.h)).astype(np.int32)*8)
        high=(np.ceil((o.max(0)+33.)/(8*native.h)).astype(np.int32)*8)
        width=int(max(high-low)+8)
        keys=np.fromiter(native._tiles,np.int64);ids=np.fromiter(native._tiles.values(),np.int64)
        slabs=np.array([s.ctypes.data for s in native._slabs],dtype=np.uintp)
        self.ptr=self.lib.dev_grid(low.ctypes.data,width,native.h,len(keys),keys.ctypes.data,ids.ctypes.data,slabs.ctypes.data)
        self.fallbacks=0
    def close(self):
        if self.ptr:self.lib.dev_release(self.ptr);self.ptr=None
    def cast(self,o,d,r):
        o,d,r=map(np.ascontiguousarray,(o,d,r))
        pred=np.empty(len(r));free=np.zeros(len(r),np.uint8)
        if not self.lib.dev_cast(self.ptr,len(r),o.ctypes.data,d.ctypes.data,r.ctypes.data,pred.ctypes.data,free.ctypes.data):
            self.fallbacks+=1
            pred=self.original.cast_rays(o,d)
            f,_,sup,_=self.native.eval_value_and_grad(o+d*r[:,None])
            free=(~np.isfinite(pred))&sup&(f>self.native.h)
        return pred,free.astype(bool)

def terms(pred,free,r,sigma):
    ok=np.isfinite(pred)
    value=np.zeros(len(r));value[free]=np.log(.02)
    value[ok]=np.logaddexp(np.log(.02),np.log(.98*29.3/(np.sqrt(2*np.pi)*sigma))-.5*((r[ok]-pred[ok])/sigma)**2)
    return value

class Likelihood:
    def __init__(self,grid,T,rays,cov,sd):
        self.grid=grid;self.T=T
        self.o,self.d,self.r,_=rays
        self.L=np.linalg.cholesky(cov);self.sd=sd
    def geometry(self,x,ids):
        pose=self.T@exp6(self.L@x)
        o=self.o[ids]@pose[:3,:3].T+pose[:3,3];d=self.d[ids]@pose[:3,:3].T;r=self.r[ids]
        pred,free=self.grid.cast(o,d,r)
        return pose,o,d,r,pred,free
    def score(self,x,ids=slice(None)):
        _,_,_,r,p,f=self.geometry(x,ids)
        return terms(p,f,r,self.sd).sum()
