"""Importance proposals only. Numerical searches never alter the dev evidence model."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc
from token_field.stage3_loop.s32_pgo import jright
from s35_kernel import terms

def local_system(like,x,ids):
    T,o,d,r,p,free=like.geometry(x,ids)
    value=terms(p,free,r,like.sd).sum()*len(like.r)/len(ids)-.5*(x@x)
    ok=np.isfinite(p)
    if not ok.any():return value,x.copy(),np.eye(6)
    _,grad,_,_=like.grid.native.eval_value_and_grad(o[ok]+d[ok]*p[ok,None])
    slope=np.einsum("ij,ij->i",grad,d[ok])
    # Damped inverse slopes give a bounded proposal derivative at grazing roots.
    # Every ray, including these roots and unsupported rays, enters the exact score.
    norm=np.linalg.norm(grad,axis=1)
    inv=slope/(slope*slope+(.05*norm)**2+1e-30)
    n=(grad@T[:3,:3])*inv[:,None]
    pt=like.o[ids][ok]+like.d[ids][ok]*p[ok,None]
    J=np.c_[np.cross(pt,n),n]@jright(like.L@x)@like.L
    err=r[ok]-p[ok]; sigma=like.sd
    loghit=np.log(.98*29.3/(sigma*np.sqrt(2*np.pi)))-.5*(err/sigma)**2
    w=np.exp(loghit-np.logaddexp(loghit,np.log(.02)))*len(like.r)/(len(ids)*sigma*sigma)
    H=np.eye(6)+J.T@(w[:,None]*J)
    gradient=x+J.T@(w*err)
    return value,gradient,H

def refine(like,x,ids,iterations):
    scale=len(like.r)/len(ids)
    for _ in range(iterations):
        v,g,H=local_system(like,x,ids)
        dx=np.linalg.solve(H,g)
        for alpha in (1.,.5,.25,.125):
            trial=x-alpha*dx
            if scale*like.score(trial,ids)-.5*(trial@trial)>v:
                x=trial;break
        else:break
    return x

def proposals(like,seed):
    rng=np.random.default_rng(seed)
    ids=rng.permutation(len(like.r))
    small=ids[:384]; mid=ids[:1536]; large=ids[:6144]
    zero=np.zeros(6); starts=[zero]
    for j,scale in enumerate((1.,8.,32.,64.)):
        u=qmc.Sobol(6,scramble=True,seed=seed+j).random_base2(4)
        starts.extend(scale*ndtri(u))
    def rank(xs,subset):
        return sorted(xs,key=lambda x:len(like.r)/len(subset)*like.score(x,subset)-.5*(x@x),reverse=True)
    best=rank(starts,small)[:3]+[zero]
    moves=[refine(like,x,mid,7) for x in best]
    seeds=rank(moves,large)[:2]
    modes=[refine(like,x,large,6) for x in seeds]+[zero]
    modes.sort(key=lambda x:like.score(x)-.5*(x@x),reverse=True)
    x=modes[0]
    # A full-ray refinement evaluates the exact posterior objective in its line search.
    if len(like.r)>len(large):
        x=refine(like,x,np.arange(len(like.r)),3)
    _,_,H=local_system(like,x,large)
    cov=np.linalg.inv(H); L=np.linalg.cholesky(.5*(cov+cov.T))
    # Full-ray pilot around the smooth mode accommodates discrete visibility or march branches.
    trial=x+ndtri(qmc.Sobol(6,scramble=True,seed=seed+11).random_base2(4))@L.T
    refined=max([x,*trial],key=lambda t:like.score(t)-.5*(t@t))
    alt=modes[1]
    _,_,H2=local_system(like,alt,large)
    c2=np.linalg.inv(H2);L2=np.linalg.cholesky(.5*(c2+c2.T))
    mixture=[(zero,np.eye(6)),(refined,L),(x,3*L),(alt,2*L2)]
    return mixture,dict(dev_mode_standard_normal_norm=float(np.linalg.norm(refined)),
                        dev_mode_joint_log_likelihood=float(like.score(refined)),
                        dev_mode_log_prior_penalty=float(.5*(refined@refined)),
                        dev_proposal_centres=[a.tolist() for a,b in mixture],
                        dev_proposal_cholesky=[b.tolist() for a,b in mixture])
