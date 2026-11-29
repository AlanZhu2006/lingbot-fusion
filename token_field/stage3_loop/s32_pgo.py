"""SE(3) Student-t Gauss–Newton. Exact chain elimination for a single loop."""
import numpy as np
from scipy.spatial.transform import Rotation

NU=4.
EPS=np.finfo(float).eps


def skew(x):
    x=np.asarray(x)
    m=np.zeros(x.shape[:-1]+(3,3))
    m[...,0,1]=-x[...,2]; m[...,0,2]=x[...,1]
    m[...,1,0]=x[...,2]; m[...,1,2]=-x[...,0]
    m[...,2,0]=-x[...,1]; m[...,2,1]=x[...,0]
    return m


def transp(m):
    return np.swapaxes(m,-2,-1)


def mv(m,x):
    return (m@x[...,None])[...,0]


def invT(T):
    out=T.copy()
    out[...,:3,:3]=transp(T[...,:3,:3])
    out[...,:3,3]=-mv(out[...,:3,:3],T[...,:3,3])
    return out


def adj(T):
    out=np.zeros(T.shape[:-2]+(6,6))
    R=T[...,:3,:3]
    out[...,:3,:3]=out[...,3:,3:]=R
    out[...,3:,:3]=skew(T[...,:3,3])@R
    return out


def V(w):
    theta=np.linalg.norm(w,axis=-1)[...,None,None]
    W=skew(w)
    a=.5*np.sinc(theta/(2*np.pi))**2
    # Taylor expansion below the cancellation range of 1-sinc(theta).
    safe=np.maximum(theta,np.sqrt(EPS))
    b=np.where(theta<EPS**.125,1/6-theta**2/120+theta**4/5040,(1-np.sinc(theta/np.pi))/safe**2)
    return np.eye(3)+a*W+b*(W@W)


def exp6(x):
    x=np.asarray(x)
    T=np.broadcast_to(np.eye(4),x.shape[:-1]+(4,4)).copy()
    w=x[...,:3]
    T[...,:3,:3]=Rotation.from_rotvec(w.reshape(-1,3)).as_matrix().reshape(T[...,:3,:3].shape)
    T[...,:3,3]=mv(V(w),x[...,3:])
    return T


def log6(T):
    w=Rotation.from_matrix(T[...,:3,:3].reshape(-1,3,3)).as_rotvec().reshape(T.shape[:-2]+(3,))
    v=np.linalg.solve(V(w),T[...,:3,3,None])[...,0]
    return np.concatenate([w,v],axis=-1)


def jright(x):
    """Analytic right Jacobian, sum of powers of -ad(x)/(k+1)!."""
    a=np.zeros(x.shape[:-1]+(6,6))
    a[...,:3,:3]=a[...,3:,3:]=-skew(x[...,:3])
    a[...,3:,:3]=-skew(x[...,3:])
    term=np.broadcast_to(np.eye(6),a.shape).copy(); total=term.copy(); n=1
    while True:
        n+=1
        term=(term@a)/n
        total+=term
        if np.max(np.abs(term))<=EPS:
            return total


def residuals(T,Z,anchor):
    rel=np.concatenate([invT(T[:-1])@T[1:],(invT(T[anchor])@T[-1])[None]])
    return rel,log6(invT(Z)@rel)


def cost(e,cov):
    w=np.linalg.solve(np.linalg.cholesky(cov),e[...,None])[...,0]
    s=np.sum(w*w,axis=1)
    return float((NU+6)*np.log1p(s/NU).sum()),(NU+6)/(NU+s)


def step(T,Z,cov,anchor):
    rel,e=residuals(T,Z,anchor)
    value,w=cost(e,cov)
    D=cov/w[:,None,None]
    jr=jright(e)
    # y_i = linearized log error of odometry edge i. Eliminate the
    # chain analytically, retaining one six-dimensional loop innovation.
    s=slice(anchor,-1)
    propagate=adj(invT(T[-1])@T[anchor+1:])
    jloop_inv=np.linalg.solve(jr[-1],np.eye(6))
    H=jloop_inv@propagate@jr[s]
    h=e[-1]-jloop_inv@mv(propagate,e[s]).sum(axis=0)
    gains=D[s]@transp(H)
    innovation=D[-1]+(H@gains).sum(axis=0)
    y=np.zeros_like(e[:-1])
    y[anchor:]=-mv(gains,np.linalg.solve(innovation,h))
    local=mv(jr[:-1],y)-e[:-1]
    delta=np.zeros((len(T),6))
    transitions=adj(invT(rel[:-1]))
    for i,(transport,update) in enumerate(zip(transitions,local)):
        delta[i+1]=transport@delta[i]+update
    return delta,value


def solve(initial,Z,cov,anchor):
    T=initial.copy()
    _,e=residuals(T,Z,anchor)
    initial_cost,_=cost(e,cov)
    values=[initial_cost]; lengths=[]
    while True:
        delta,val=step(T,Z,cov,anchor)
        if np.max(abs(delta))<=EPS:
            break
        scale=1.
        while scale>EPS:
            candidate=T@exp6(scale*delta)
            candidate[0]=initial[0]
            _,e=residuals(candidate,Z,anchor)
            trial,_=cost(e,cov)
            if trial<val:
                break
            scale*=.5
        else:
            break
        T=candidate; values.append(trial); lengths.append(scale)
        if val-trial<=EPS*max(1.,abs(val)):
            break
    _,e=residuals(T,Z,anchor)
    final,weights=cost(e,cov)
    return T,dict(objective_initial=initial_cost,objective_final=final,accepted_GN_steps=len(lengths),
                  cost_history=values,step_lengths=lengths,final_loop_IRLS_weight=float(weights[-1]),
                  final_step_max=float(np.max(abs(step(T,Z,cov,anchor)[0]))))
