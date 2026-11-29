"""Streaming sufficient statistics for signed dev sensor and pose scores."""
import numpy as np
from scipy.spatial import cKDTree

PAIRS=("same_cell","within_h","h_to_2h","distant_gt_2m","matched_shuffle_h_to_2h","angle_lt_1deg","angle_1_to_5deg","angle_gt_30deg","same_cell_lag1","same_cell_lag8")
def pair_moments(z,i,j):
    a,b=z[i],z[j]
    return np.array([2*len(a),a.sum()+b.sum(),a@a+b@b,2*(a@b)])
def ess(arr):
    n,s,e=arr.sum(0)
    return (e-s*s/n)/np.sum((arr[:,1]-arr[:,0]*s/n)**2)
def repeated(z,g):
    n=np.bincount(g)
    sums=np.bincount(g,weights=z)
    w=n[g]-1
    return [w.sum(),w@z,w@(z*z),sums@sums-z@z]
def stats(spin,d,history):
    c,z,rz,g,r,scoreJ,key,az,rngm,ring,inc,U=d
    rng=np.random.default_rng(spin)
    n=len(z)
    z0=z-z.mean()
    out=np.zeros((len(PAIRS),4))
    out[0]=repeated(rz-rz.mean(),g)
    near=cKDTree(c).query_pairs(.4,output_type="ndarray")
    left,right=near.T
    good=key[left]!=key[right]
    h=np.linalg.norm(c[left]-c[right],axis=1)<=.2
    sl=left[good&~h]; sr=right[good&~h]
    out[1]=pair_moments(z0,left[good&h],right[good&h])
    out[2]=pair_moments(z0,sl,sr)
    # Preserve representative ring, 5-m range bin and incidence quartile.
    strata=ring*1000+(rngm//5).astype(int)*10+np.minimum((inc*4).astype(int),3)
    order=np.argsort(strata,kind="stable")
    perm=order[np.lexsort((rng.random(n),strata[order]))]
    zp=z0.copy(); zp[order]=z0[perm]
    out[4]=pair_moments(zp,sl,sr)
    x,y=rng.integers(0,n,(2,12*n))
    distinct=key[x]!=key[y]
    far=np.linalg.norm(c[x]-c[y],axis=1)>2
    out[3]=pair_moments(z0,x[far],y[far])
    angle=np.abs((az[x]-az[y]+np.pi)%(2*np.pi)-np.pi)*180/np.pi
    for j,mask in enumerate((angle<1,(angle>=1)&(angle<5),angle>30),5):
        use=mask&distinct
        out[j]=pair_moments(z0,x[use],y[use])
    ku,inv,count=np.unique(key,return_inverse=True,return_counts=True)
    zu=np.bincount(inv,weights=z)/count
    zu-=zu.mean()
    for j,lag in enumerate((1,8),8):
        if spin-lag in history:
            old,vals=history[spin-lag]
            _,i,k=np.intersect1d(ku,old,assume_unique=True,return_indices=True)
            a,b=zu[i],vals[k]
            out[j]=[2*len(a),a.sum()+b.sum(),a@a+b@b,2*(a@b)]
    history[spin]=ku,zu
    history.pop(spin-8,None)
    counts=np.bincount(g); mean=np.bincount(g,weights=r)/counts
    oc=[]
    for m in range(1,6):
        use=(counts==m) if m<5 else (counts>=5)
        q=mean[use]; v=r[use[g]]
        oc.append([len(q),len(v),q.sum(),q@q,v.sum(),v@v])
    score=scoreJ*(5*z/(4+z*z))[:,None]
    pose=np.zeros(7)
    if U is not None:
        # U U^T = J Pminus J^T in standardized cell units, including endpoint cross-blocks.
        uc=U-U.mean(0)
        pose[:3]=[np.einsum("ij,ij->",U,U),U.sum(0)@U.sum(0),n]
        for offset,i,j in [(3,sl,sr),(5,x[far],y[far])]:
            # Chunking bounds scratch space on dense dev scans.
            cov=0.
            for start in range(0,len(i),4096):
                cov+=np.einsum("ij,ij->",uc[i[start:start+4096]],uc[j[start:start+4096]])
            pose[offset:offset+2]=[cov,len(i)]
    return dict(pair=out,occupancy=oc,scalar=[n,z.sum(),z@z],ray=[len(rz),rz.sum(),rz@rz],
                score=score.sum(0),meat=score.T@score,pose=pose)
