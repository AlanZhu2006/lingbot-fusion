"""A split spin retains its nuisance through early retirement of one firing interval."""
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import round2
from spin_common_mode import SpinGraph,SpinLaser,SpinTwist,SpinPrior,eg,tagged_design


class LinearSpinEdge(SpinLaser):
    def __init__(self,keys,mats,offset):
        self.mats=mats
        self.offset=offset
        self.association=(None,None,np.zeros(len(offset)),None,None)
        eg.Factor.__init__(self,keys,self.rows,"lidar")

    def rows(self,*nodes):
        residual=self.offset+sum(J@n.x for J,n in zip(self.mats,nodes))
        return eg.gaussian(residual,*self.mats)


def profiled_cost(graph,keys,depart_width,kept_step):
    M,_=eg.assemble(graph.factors,keys,graph.X)
    D=M[:,:depart_width]
    b=M[:,depart_width:-1]@kept_step+M[:,-1]
    if depart_width:
        b=b+D@np.linalg.lstsq(D,-b,rcond=None)[0]
    return b@b


def main():
    rng=np.random.default_rng(20261128)
    graph=SpinGraph.__new__(SpinGraph)
    cm=("lidar_cm",2)
    graph.count=dict(lidar_cm_removed=0,lidar=0)
    graph.X={k:eg.Vector(np.zeros(6)) for k in (0,1,2)}
    graph.X[cm]=SpinTwist(np.zeros(6))
    graph.factors=[SpinPrior(cm)]
    graph.imu_edges={}
    for k in (0,1,2):
        graph.add_prior(k,np.eye(6))
    for pair in ((0,1),(1,2)):
        graph.factors.append(LinearSpinEdge([*pair,cm],[rng.normal(size=(12,6)) for _ in range(3)],rng.normal(size=12)))
    M,tags=tagged_design(graph.factors,[0,2,cm,1],graph.X)
    assert np.count_nonzero(tags==4)==6 and np.count_nonzero(tags==2)==24
    test_steps=rng.normal(size=(8,6))
    exact=np.array([profiled_cost(graph,[0,2,cm,1],18,step) for step in test_steps])
    graph.marginalize([0])
    assert cm in graph.X and len([f for f in graph.factors if isinstance(f,SpinPrior)])==1
    part=np.array([profiled_cost(graph,[2,cm,1],12,step) for step in test_steps])
    graph.marginalize([2])
    assert cm not in graph.X and graph.count["lidar_cm_removed"]==1
    final=np.array([profiled_cost(graph,[1],0,step) for step in test_steps])
    err=float(np.max(np.abs(np.r_[part-exact,final-exact])))
    np.testing.assert_allclose([part,final],np.broadcast_to(exact,(2,len(exact))),rtol=1e-12,atol=1e-12)
    with (round2.OUT/"round3/cm_lifetime_check.json").open("x") as f:
        json.dump(dict(n_trial_steps=len(exact),prior_rows=6,split_intervals=2,
                       survived_first_retirement=True,removed_with_last_interval=True,
                       max_abs_profiled_cost_delta=err),f,indent=2)


if __name__=="__main__":
    main()
