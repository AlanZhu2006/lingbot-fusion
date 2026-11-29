"""Multi-edge assembly of the S3-2 right-increment SE(3) normal equations.

Node 0 is fixed. When cross-session edges exist, the last node is the single
rigid transform of the entire OQ01 prior map into the OQ02 chart.
"""
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from token_field.stage3_loop.s32_pgo import EPS, adj, cost, exp6, invT, jright, log6


def solve(initial, source, target, offsets, Z, cov):
    T = initial.copy()
    eye = np.eye(6)
    source,target = np.asarray(source),np.asarray(target)
    inv_z, inv_offsets = invT(Z), adj(invT(offsets))
    lower = np.linalg.cholesky(cov)
    def evaluate(poses):
        rel=invT(poses[source] @ offsets) @ poses[target]
        residual=log6(inv_z @ rel)
        obj,weights=cost(residual,cov)
        return rel,residual,obj,weights
    rel,e,objective,w=evaluate(T)
    start=objective
    steps=0
    while True:
        jr=np.linalg.solve(jright(e),np.broadcast_to(eye,(len(e),6,6)))
        whitened = np.linalg.solve(lower,jr)*np.sqrt(w)[:,None,None]
        residual = np.linalg.solve(lower,e[...,None])[...,0]*np.sqrt(w)[:,None]
        blocks = (-whitened@adj(invT(rel))@inv_offsets, whitened)
        rows=[]; cols=[]; values=[]
        for indices,M in zip((source,target),blocks):
            mask=indices!=0
            if not mask.any(): continue
            shape=M[mask].shape
            rows.append(np.broadcast_to(np.flatnonzero(mask)[:,None,None]*6+np.arange(6)[None,:,None],shape).ravel())
            cols.append(np.broadcast_to((indices[mask,None,None]-1)*6+np.arange(6)[None,None,:],shape).ravel())
            values.append(M[mask].ravel())
        J=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),
                     shape=(6*len(Z),6*(len(T)-1))).tocsc()
        norm=np.sqrt(np.asarray(J.power(2).sum(0)).ravel())
        assert np.all(norm>0)
        J=J@diags(1/norm)
        delta=(spsolve((J.T@J).tocsc(),-J.T@residual.ravel())/norm).reshape(-1,6)
        assert np.isfinite(delta).all()
        if np.abs(delta).max()<=EPS: break
        scale=1.
        while scale>EPS:
            candidate=T.copy()
            candidate[1:]=T[1:]@exp6(scale*delta)
            trial=evaluate(candidate)
            if trial[2]<objective: break
            scale*=.5
        else: break
        prev=objective
        T=candidate
        rel,e,objective,w=trial
        steps+=1
        if prev-objective<=EPS*max(1.,abs(prev)): break
    return T,dict(initial=start,final=objective,steps=steps)
