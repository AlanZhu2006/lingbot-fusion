"""CPU regression checks on small deterministic arrays."""
import numpy as np
from dev_stats import pair_moments, ess

def test():
    v=np.array([1.,2.,4.,-1.])
    a,b=np.array([0,1]),np.array([2,3])
    s=pair_moments(v,a,b)
    assert np.allclose(s,[4,6,22,4])
    samples=np.array([[2.,2.,2.],[2.,-2.,2.]])
    assert ess(samples)==.5

if __name__=="__main__":
    test()
