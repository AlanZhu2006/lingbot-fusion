"""Read a committed sparse chart without access to source observations or query imagery."""
import numpy as np
from scipy.spatial import cKDTree
from token_field.stage0_implicit.scalar_field import _BIAS, _OFF, _pack
from .common import ARMS, H, SEED

def centers(keys):
    mask = (1<<20)-1
    xyz = np.column_stack((keys>>40,(keys>>20)&mask,keys&mask))-_BIAS
    return (xyz+.5)*H

def kernel(dist):
    t = dist / (2*H)
    return np.maximum(1-t, 0)**4 * (4*t+1)

def edges(points, tree):
    lists = tree.query_ball_point(points, 2*H)
    count = np.fromiter(map(len,lists),np.int64,len(lists))
    row = np.repeat(np.arange(len(points)),count)
    col = np.fromiter((j for part in lists for j in part),np.int64,len(row))
    w = kernel(np.linalg.norm(points[row]-tree.data[col],axis=1))
    keep = w>0
    return row[keep],col[keep],w[keep]

def interpolate(points, tree, features):
    row,col,w = edges(points,tree)
    return interpolate_edges(len(points), row, col, w, features)

def interpolate_edges(n, row, col, w, features):
    val = np.zeros((n,features.shape[1]))
    np.add.at(val,row,features[col]*w[:,None])
    den = np.bincount(row,weights=w,minlength=n)
    return np.divide(val,den[:,None],out=val,where=den[:,None]>0)

def normalized(x):
    lengths = np.linalg.norm(x,axis=1,keepdims=True)
    return np.divide(x,lengths,out=np.zeros_like(x),where=lengths>0)

class Chart:
    def __init__(self, a):
        self.a = a
        assert a['h'] == H
        self.anchor = a['anchor']
        self.tokens = cKDTree(centers(a['token_key']))
        self.residuals = cKDTree(centers(a['residual_key']))
        shuffled = np.random.default_rng(SEED).permutation(len(a['true']))
        self.payload = np.concatenate((a['true'],a['true'][shuffled],a['decoded']),axis=1)
        # Read each residual cell's own stored token when present. Otherwise use
        # the same committed-chart interpolation that defines a query token.
        rpos = self.residuals.data
        residual_tokens = np.empty((len(rpos),192))
        for lo in range(0,len(rpos),1024):
            residual_tokens[lo:lo+1024] = interpolate(rpos[lo:lo+1024],self.tokens,self.payload)
        shared,ri,ti = np.intersect1d(a['residual_key'],a['token_key'],assume_unique=True,return_indices=True)
        residual_tokens[ri] = self.payload[ti]
        self.res_features = normalized(residual_tokens.reshape(-1,64)).reshape(-1,3,64)

    def scalar(self, key, weights, field):
        ids = self.a[field+'_key']
        ix = np.searchsorted(ids,key).clip(max=len(ids)-1)
        valid = (ids[ix] == key).all(axis=1)
        return (self.a[field+'_value'][ix]*weights).sum(axis=1), valid

    def domain(self, pts, arm):
        key = _pack(np.floor(pts/H).astype('i8')[:,None,:]+_OFF[None,:,:])
        def supported(field):
            keys = self.a[field+'_key']
            ix = np.searchsorted(keys,key).clip(max=len(keys)-1)
            return (keys[ix]==key).all(axis=1)
        return np.where((arm!=0)&supported('depth'),2,supported('lidar').astype('i1'))

    def read(self, pts):
        n = len(pts)
        grid = pts/H
        base = np.floor(grid).astype('i8')
        frac = grid-base
        key = _pack(base[:,None,:]+_OFF[None,:,:])
        weights = np.where(_OFF[None,:,:],frac[:,None,:],1-frac[:,None,:]).prod(axis=-1)
        fl,ls = self.scalar(key,weights,'lidar')
        fd,ds = self.scalar(key,weights,'depth')
        value = np.tile(np.where(ds,fd,fl)[:,None],(1,len(ARMS)))
        domain = np.tile(np.where(ds,2,ls.astype('i1'))[:,None],(1,len(ARMS)))
        value[:,0], domain[:,0] = fl, ls
        opportunity = np.zeros(n,bool)
        depth_ids = np.flatnonzero(ds)
        if len(depth_ids) == 0:
            return value,domain,opportunity
        y = pts[depth_ids]
        row,col,w = edges(y,self.residuals)
        if len(row) == 0:
            return value,domain,opportunity
        e = self.a['residual'][col]
        smallest = np.full(len(y),np.inf)
        largest = np.full(len(y),-np.inf)
        np.minimum.at(smallest,row,e)
        np.maximum.at(largest,row,e)
        opportunity[depth_ids] = smallest < largest
        tau = interpolate(y,self.tokens,self.payload).reshape(-1,64)
        query = normalized(tau).reshape(-1,3,64)
        sims = np.einsum('ijk,ijk->ij',query[row],self.res_features[col]).clip(-1,1)
        for j,weight in enumerate((w,*(w*(1+sims[:,i]) for i in range(3))),2):
            den = np.bincount(row,weights=weight,minlength=len(y))
            num = np.bincount(row,weights=weight*e,minlength=len(y))
            value[depth_ids,j] += np.divide(num,den,out=np.zeros_like(num),where=den>0)
        return value,domain,opportunity

def common_component(chart, origins, dirs, lo, hi, arms, expected):
    """Support is constant within an open voxel. Check every voxel of each bracket."""
    p0 = origins+lo[:,None]*dirs
    p1 = origins+hi[:,None]*dirs
    cell0,cell1 = np.floor(p0/H),np.floor(p1/H)
    # A half-cell march step crosses at most one face per coordinate.
    plane = np.maximum(cell0,cell1)*H
    crossing = np.divide(plane-origins,dirs,out=np.zeros_like(dirs),where=dirs!=0)
    crossing = np.where((cell0!=cell1)&(crossing>lo[:,None])&(crossing<hi[:,None]),
                        crossing,hi[:,None])
    breaks = np.sort(np.column_stack((lo,crossing,hi)),axis=1)
    row,interval = np.nonzero(np.diff(breaks,axis=1)>0)
    mid = (breaks[row,interval]+breaks[row,interval+1])*.5
    dom = chart.domain(origins[row]+mid[:,None]*dirs[row],arms[row])
    valid = np.ones(len(lo),bool)
    np.logical_and.at(valid,row,dom==expected[row])
    return valid

def cast(chart, origins, dirs):
    """Per-firing origins; one field sample grid for all six arms, then individual roots."""
    steps = np.arange(.7,30.+1e-9,H/2)
    pred = np.full((len(origins),len(ARMS)),np.nan)
    opp = np.zeros(len(origins),bool)
    for lo in range(0,len(origins),16):
        o,d = origins[lo:lo+16],dirs[lo:lo+16]
        pts = o[:,None,:]+steps[None,:,None]*d[:,None]
        value,dom,comp = chart.read(pts.reshape(-1,3))
        shape = (len(o),len(steps),len(ARMS))
        value,dom = value.reshape(shape),dom.reshape(shape)
        comp = comp.reshape(len(o),-1)
        nearest = np.where(comp,steps[None,:],np.inf).min(axis=1)
        cross = ((dom[:,:-1]>0) & (dom[:,:-1]==dom[:,1:]) &
                 (value[:,:-1]>0) & (value[:,1:]<=0))
        # Reject a bracket whose refinement leaves its supported component.
        while cross.any():
            r,arm = np.nonzero(cross.any(axis=1))
            k = np.argmax(cross[r,:,arm],axis=1)
            lower,upper = steps[k],steps[k+1]
            valid = common_component(chart,o[r],d[r],lower,upper,arm,dom[r,k,arm])
            for _ in range(3):
                mid = .5*(lower+upper)
                f,region,local_comp = chart.read(o[r]+mid[:,None]*d[r])
                ix = np.arange(len(r))
                valid &= region[ix,arm] == dom[r,k,arm]
                pos = f[ix,arm]>0
                lower, upper = np.where(pos,mid,lower),np.where(pos,upper,mid)
                visited = (arm==3)&local_comp
                np.minimum.at(nearest,r[visited],mid[visited])
            pred[lo+r[valid],arm[valid]] = .5*(lower[valid]+upper[valid])
            cross[r,k,arm] = False
            cross[r[valid],:,arm[valid]] = False
        true_root = pred[lo:lo+len(o),3]
        opp[lo:lo+len(o)] = np.isfinite(nearest) & (nearest<=np.where(np.isfinite(true_root),true_root,30.))
    return pred,opp
