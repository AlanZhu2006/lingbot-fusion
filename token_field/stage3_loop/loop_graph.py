"""One fixed-anchor measurement in the ordinary D2 lag, at frame 300."""
import json
from pathlib import Path
import numpy as np
from token_field.stage1_diag import event_graph_map as eg
from token_field.stage1_diag.visual_factors import relative_pose
from token_field.stage1_diag.preintegration import Node
from token_field.stage1_diag.vce import redundancy
from token_field.stage1_diag.vce_graph import VarianceGraph
from .pnp import ANCHOR,QUERY,measure


class FixedCameraFactor(eg.Factor):
    def __init__(self,key,frozen_camera,ic,measurement,whitener):
        # relative_pose expects an IMU node and applies ic to get its camera.
        frozen_body=frozen_camera@np.linalg.inv(ic)
        self.anchor=Node(frozen_body[:3,:3],frozen_body[:3,3])
        self.ic=ic
        self.measurement=measurement
        self.W=whitener
        self.variance=1.
        # group=None keeps calibrated rows in the global design without
        # attributing them to any of the four established D2 sensor groups.
        super().__init__([key],self.rows)

    def rows(self,current):
        r,_,B,_=relative_pose(self.anchor,current,0.,self.ic,self.measurement)
        w=self.W/np.sqrt(self.variance)
        return eg.gaussian(w@r,w@eg.blocks(current,B))


class LoopGraph(VarianceGraph):
    def __init__(self,*args,record_path,**kwargs):
        super().__init__(*args,**kwargs)
        self.record_path=Path(record_path)
        self.old_depth=None
        self.loop=None
        self.audit=None
        self.measured=False

    def exposure(self,k,c,t,measurement,depth,K,conf):
        super().exposure(k,c,t,measurement,depth,K,conf)
        if c==ANCHOR:
            self.old_depth=depth.copy()
            self.old_K=K.astype(float).copy()
            self.anchor_key=k
            self.anchor_time=t
        if c!=QUERY:
            return
        assert self.loop is None and self.anchor_key not in self.X and ANCHOR in self.mapped
        assert np.array_equal(self.old_K,K)
        scale=np.exp(self.live_eta[ANCHOR])
        target,W,stats=measure(self.old_depth,scale,self.old_K)
        frozen=self.mapped[ANCHOR].copy()
        self.loop=FixedCameraFactor(k,frozen,self.ic,target,W)
        self.factors.append(self.loop)
        self.count["loop"]=6
        self.audit=dict(anchor_frame=ANCHOR,anchor_key=self.anchor_key,anchor_time=float(self.anchor_time),
             query_frame=QUERY,query_key=k,query_time=float(t),fixed_anchor=frozen.tolist(),
             live_anchor=self.live[ANCHOR].tolist(),insertions=1,active_loop_rows=6,
             source="A1 depth at 36; this replay's causal live_eta[36]",
             pnp=stats)

    def optimize(self,spin_only=False):
        super().optimize(spin_only)
        if self.loop is None or self.measured:
            return
        assert not spin_only and self.nav==self.loop.keys[0]
        keys=list(dict.fromkeys(k for f in self.factors for k in f.keys))
        tags=[]
        def tagged():
            for f in self.factors:
                start=len(tags)
                yield f
                if f is self.loop:
                    assert len(tags)-start==6
                    tags[start:]=[4]*6
        M,_=eg.assemble(tagged(),keys,self.X,tags=tags)
        tags=np.array(tags)
        red=float(redundancy(M[:,:-1],tags,5)[4])
        energy=float(M[tags==4,-1]@M[tags==4,-1])
        fifth=red>=1.
        if fifth:
            self.loop.variance=energy/red
            assert self.loop.variance>0 and np.isfinite(self.loop.variance)
        self.audit.update(group5_estimated=fifth,loop_redundancy=red,postfit_energy=energy,
                          nominal_variance_used_at_300=1.,subsequent_covariance_multiplier=self.loop.variance,
                          loop_observations_used_for_VCE=int(fifth),window_traces_used=1)
        with self.record_path.open("x") as f:
            json.dump(self.audit,f,indent=2,allow_nan=False)
        self.measured=True
