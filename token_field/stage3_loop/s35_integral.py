"""Defensive multiple-importance integration of one dev whole-spin likelihood."""
import numpy as np
from scipy.special import logsumexp,ndtri
from scipy.stats import qmc
from scipy.linalg import solve_triangular

def integrate(score,mixture,seed,n_rays,max_power=6):
    """Equal stratification of proposal components; self-normalize exact prior/q weights."""
    M=len(mixture); X=[]; lw=[]; bs=[]
    for rep in range(2):
        points=[]
        for j,(mu,L) in enumerate(mixture):
            u=qmc.Sobol(6,scramble=True,seed=seed+100*rep+j).random_base2(max_power)
            points.append(ndtri(u)@L.T+mu)
        x=np.stack(points,axis=1).reshape(-1,6)
        logs=[]
        for mu,L in mixture:
            d=solve_triangular(L,(x-mu).T,lower=True).T
            logs.append(-.5*np.einsum("ij,ij->i",d,d)-np.log(np.diag(L)).sum())
        X.append(x);lw.append(-.5*np.einsum("ij,ij->i",x,x)-logsumexp(logs,axis=0)+np.log(M));bs.append([])
    trace=[];previous=None
    for power in range(2,max_power+1):
        n=M*(2**power)
        vals=[];ess=[];logs=[];weights=[]
        for rep in range(2):
            bs[rep].extend(float(score(x)) for x in X[rep][len(bs[rep]):n])
            w=lw[rep][:n];v=np.asarray(bs[rep])+w
            vals.append(float(logsumexp(v)-logsumexp(w)))
            ess.append(float(1/np.sum(np.exp(v-logsumexp(v))**2)))
            logs.extend(v);weights.extend(w)
        evidence=float(logsumexp(logs)-logsumexp(weights))
        change=None if previous is None else abs(previous-evidence)
        diff=abs(vals[0]-vals[1])
        tol=max(.01,.001*n_rays)
        sign_agree=all((x>0)==(evidence>0) for x in vals)
        delta=max(diff,change if change is not None else np.inf)
        stable=sign_agree and (abs(evidence)>2*delta or delta<.01)
        numerical=previous is not None and delta<=tol and min(ess)>=3
        trace.append(dict(dev_evaluations=2*n,dev_independent_log_bf=vals,dev_log_bf=evidence,
                          dev_doubling_delta=change,dev_between_scrambles_delta=diff,dev_numerator_ess=ess))
        if numerical and stable:break
        previous=evidence
    return dict(dev_log_bf=evidence,dev_accept=evidence>0,dev_decision_stable=stable,
                dev_value_converged=numerical,dev_tolerance_nats=tol,dev_quadrature=trace)
