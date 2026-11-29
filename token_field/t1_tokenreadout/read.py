"""Shared training and evaluation feature computation from immutable numerical chart arrays."""
import numpy as np
from scipy.spatial import cKDTree
from token_field.stage0_implicit.scalar_field import _OFF,_pack
from token_field.t0_tokenmap.chart import Chart as T0Chart, centers, edges, interpolate_edges, normalized
from .common import H,SEED

class ReadChart:
    def __init__(self,a):
        self.a=a
        assert float(a['h'])==H
        self.anchor=a['anchor']
        self.tokens=cKDTree(centers(a['token_key']))
        self.residuals=cKDTree(centers(a['residual_key']))
        perm=np.random.default_rng(SEED).permutation(len(a['true']))
        self.payload=np.concatenate([a['true'],a['true'][perm],a['decoded']],axis=1)

    def domain(self,pts,arm):
        # T0 arm 1 has the joint depth-first / LiDAR-fallback domain.
        return T0Chart.domain(self,pts,1)

    def lookup(self,key,w,field):
        keys=self.a[field+'_key']
        idx=np.searchsorted(keys,key).clip(max=len(keys)-1)
        val=self.a[field+'_value'][idx]
        return (val*w).sum(1),(keys[idx]==key).all(1),idx,val

    def features(self,pts):
        grid=pts/H
        base=np.floor(grid).astype('i8')
        frac=grid-base
        key=_pack(base[:,None,:]+_OFF)
        axis_w=np.where(_OFF[None,:,:],frac[:,None,:],1-frac[:,None,:])
        w=axis_w.prod(axis=2)
        fd,ds,ix,corner=self.lookup(key,w,'depth')
        fl,ls,_,_=self.lookup(key,w,'lidar')
        domain=np.where(ds,2,ls.astype('i1'))
        field=np.where(ds,fd,fl)
        y=pts[ds]
        f=frac[ds]
        vals=corner[ds]
        weights=axis_w[ds]
        grad=np.column_stack([np.sum(vals*(2*_OFF[:,axis]-1)*weights[:,:,(axis+1)%3]*weights[:,:,(axis+2)%3],axis=1)/H for axis in range(3)])
        precision=self.a['depth_weight'][ix[ds]].min(axis=1)
        row,col,rw=edges(y,self.residuals)
        mass=np.bincount(row,weights=rw,minlength=len(y))
        residual=np.bincount(row,weights=rw*self.a['residual'][col],minlength=len(y))
        residual=np.divide(residual,mass,out=np.zeros(len(y),dtype=float),where=mass>0)
        tr,tc,tw=edges(y,self.tokens)
        token_support=np.bincount(tr,minlength=len(y))>0
        v=interpolate_edges(len(y),tr,tc,tw,self.payload)
        geometry=np.column_stack((fd[ds]/H,grad,f-.5,np.log1p(precision)/np.log(201.),
                      ls[ds],np.where(ls[ds],fl[ds]/H,0),residual/H,mass>0,token_support,np.log1p(v[:,128:])))
        assert geometry.shape==(len(y),77)
        tokens=8*normalized(v[:,:128].reshape(-1,64)).reshape(-1,128)
        return field,domain,geometry.astype('f4'),tokens.astype('f4')

class LearnedChart(ReadChart):
    def __init__(self,a,models):
        super().__init__(a)
        self.models=models

    def read(self,pts):
        import torch
        fd,dom,geometry,token=self.features(pts)
        value=np.repeat(fd[:,None],6,axis=1)
        if len(geometry):
            with torch.inference_mode():
                g=torch.from_numpy(geometry)
                true,shuf=torch.from_numpy(token).split(64,dim=-1)
                inputs=(torch.zeros_like(true),true,shuf)
                for i,m in enumerate(self.models):
                    value[dom==2,i]+=m(g,inputs[i%3]).numpy()
        return value,np.broadcast_to(dom[:,None],value.shape),np.zeros(len(fd),bool)
