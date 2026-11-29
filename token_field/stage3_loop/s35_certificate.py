"""Dev one-sided positive-evidence certificate, independent of integration accuracy."""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import beta

N_DEV_CANDIDATES=144
TRIALS=4
THRESHOLD=24.

def lower_bound(score,mixture,seed):
    # For each single Gaussian q, E_q exp(B + log p/q) is the required integral.
    # Fix the score threshold before sampling. Conditional on each pilot proposal
    # the independent draws give a binomial bound on its exceedance probability.
    rng=np.random.default_rng([seed,351012])
    alpha=.01/(N_DEV_CANDIDATES*len(mixture))
    events=[];bounds=[]
    for mu,L in mixture:
        z=rng.standard_normal((TRIALS,6))
        x=z@L.T+mu
        lw=.5*((z*z).sum(axis=1)-(x*x).sum(axis=1))+np.log(np.diag(L)).sum()
        k=sum(score(v)+w>=THRESHOLD for v,w in zip(x,lw))
        events.append(int(k))
        if k:
            bounds.append(float(THRESHOLD+np.log(beta.ppf(alpha,k,TRIALS+1-k))))
    return dict(study="dev",dev_trials_per_component=TRIALS,dev_exceedances=events,
                dev_fixed_log_threshold=THRESHOLD,dev_family_coverage=.99,
                dev_log_bf_lower_bound=max(bounds,default=None))
