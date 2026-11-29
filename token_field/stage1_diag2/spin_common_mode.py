"""D8. One shared right body perturbation and one Gaussian prior per physical spin."""
from functools import cached_property
import json
import numpy as np
from scipy.linalg import expm
from token_field.stage1_diag import event_graph_map as eg, field, replay
from token_field.stage1_diag.preintegration import exp, right, skew
from token_field.stage1_diag.vce import OnlineVariance
from token_field.stage1_diag.vce_graph import VarianceGraph

NOMINAL_SD=np.repeat([np.deg2rad(0.1),0.01],3)


class SpinTwist(eg.Vector):
    """Exponential coordinates [rotation, translation] in the firing body frame."""
    def plus(self,increment):
        return SpinTwist(self.x+increment)

    @cached_property
    def rotation(self):
        return exp(self.x[:3])

    @cached_property
    def translation(self):
        return right(-self.x[:3]) @ self.x[3:]

    def transform(self,points):
        return points @ self.rotation.T+self.translation

    @cached_property
    def right_jacobian(self):
        # Upper right of this block exponential is integral_0^1 exp(-s ad_xi) ds.
        # It converts an additive change in xi into a right-local pose increment.
        K=np.zeros((12,12))
        K[:3,:3]=K[3:6,3:6]=-skew(self.x[:3])
        K[3:6,:3]=-skew(self.x[3:])
        K[:6,6:]=np.eye(6)
        return expm(K)[:6,6:]


class SpinPrior(eg.Factor):
    """Leave solver tags neutral until the VCE assembly labels these six rows."""
    def __init__(self,key):
        super().__init__([key],self.rows)
        self.sd=1.

    def rows(self,twist):
        weights=1/(NOMINAL_SD*self.sd)
        return eg.gaussian(weights*twist.x,np.diag(weights))


class SpinLaser(eg.LaserFactor):
    def rows(self,a,b,cm):
        q=cm.transform(self.q)
        y,_,R,A,B=field.firing_geometry(a,b,self.u,q,cm.transform(self.lever),True)
        self.association=field.associations(self.prior,y)
        ix,g,centers,normals,scale=self.association
        n=normals[g]
        n_body=np.einsum("ni,nij->nj",n,R[ix])
        rot=np.cross(q[ix],n_body)
        Ja=np.column_stack([np.einsum("ni,nij->nj",rot,A[ix]),(1-self.u[ix,None])*n])
        Jb=np.column_stack([np.einsum("ni,nij->nj",rot,B[ix]),self.u[ix,None]*n])
        # Right-local pose Jacobian of this firing, before composing Exp(xi).
        n_local=n_body @ cm.rotation
        Jcm=np.column_stack([np.cross(self.q[ix],n_local),n_local]) @ cm.right_jacobian
        residual=np.sum(n*(y[ix]-centers[g]),axis=1)
        rows=field.cell_sum(np.column_stack([Ja,Jb,Jcm,residual]),g,scale)
        return eg.student(rows[:,-1],[eg.blocks(a,rows[:,:6]),eg.blocks(b,rows[:,6:12]),
                                      rows[:,12:18]],False,self.sd)

    def cost_at(self,X):
        a,b,cm=(X[k] for k in self.keys)
        ix,g,centers,normals,scale=self.association
        y,_=field.firing_geometry(a,b,self.u[ix],cm.transform(self.q[ix]),cm.transform(self.lever))
        r=field.cell_sum(np.sum(normals[g]*(y-centers[g]),axis=1),g,scale)
        if self.sd is not None:
            r=r/self.sd
        nu=eg.CFG.nu
        return float((nu+1)*np.log1p(r*r/nu).sum())


def tagged_design(factors,keys,X):
    # The same frozen assembler and row order as the base solver. Override
    # only the statistical attribution of the newly introduced prior factors.
    tags=[]
    def with_labels():
        for f in factors:
            start=len(tags)
            yield f
            if isinstance(f,SpinPrior):
                assert len(tags)==start+6
                tags[start:]=[4]*6
    design,_=eg.assemble(with_labels(),keys,X,tags=tags)
    return design,np.asarray(tags)


class SpinGraph(VarianceGraph):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.online=OnlineVariance(5)
        self.used=np.ones(5)
        self.current=None
        self.count.update(lidar_cm_priors=0,lidar_cm_prior_rows=0,lidar_cm_intervals=0,
                          lidar_cm_removed=0,lidar_cm_fusion_pieces=0)

    def begin_spin(self,spin):
        assert spin==self.count["lidar_cm_priors"]
        self.current=("lidar_cm",spin)
        self.X[self.current]=SpinTwist(np.zeros(6))
        self.factors.append(SpinPrior(self.current))
        self.count["lidar_cm_priors"]+=1
        self.count["lidar_cm_prior_rows"]+=6

    def laser(self,a,b,u,q,lever):
        assert self.current in self.X and self.current[1]>=2
        self.factors.append(SpinLaser([a,b,self.current],self.field,u,q,lever))
        self.count["lidar_cm_intervals"]+=1

    def knot(self,*args,**kwargs):
        # The first two spins have only the D2 velocity bootstrap and no
        # tangent factors. After their solve their independent priors retire.
        if self.current is not None and self.current in self.X and self.current[1]<2:
            self.marginalize([self.current])
        self.current=None
        return super().knot(*args,**kwargs)

    def marginalize(self,depart):
        # Keep xi while ANY of its original laser intervals remains active.
        # If one interval leaves earlier, D2's QR retains its coupling to xi.
        departing=set(depart)
        touched=set()
        surviving=set()
        for f in self.factors:
            if isinstance(f,SpinLaser):
                target=touched if departing.intersection(f.keys[:2]) else surviving
                target.add(f.keys[2])
        complete=sorted(touched-surviving-departing)
        keys=list(depart)+complete
        self.count["lidar_cm_removed"]+=sum(isinstance(k,tuple) and k[0]=="lidar_cm" for k in keys)
        super().marginalize(keys)

    def set_weights(self,factors):
        super().set_weights(factors)
        for f in factors:
            if isinstance(f,SpinPrior):
                f.sd=self.cm_sd

    def optimize(self,spin_only=False):
        previous=self.used
        self.used=self.online.scale.copy()
        kin,bias,self.lidar_sd,self.visual_sd,self.cm_sd=np.sqrt(self.used)
        self.imu_sd=np.repeat([kin,bias],[9,6])
        self.set_weights(self.factors)
        if spin_only and self.cache_inputs is not None and not np.array_equal(previous,self.used):
            factors,keys,refs,n=self.cache_inputs
            self.set_weights(factors)
            M,_=eg.assemble(factors,keys,refs)
            self.front.M=np.linalg.qr(M,mode="r")[n:,n:]
        eg.EventGraphMAP.optimize(self,spin_only)
        keys=list(dict.fromkeys(k for f in self.factors for k in f.keys))
        M,tags=tagged_design(self.factors,keys,self.X)
        scales=self.online.observe(M[:,:-1],M[:,-1],tags,self.used)
        frame=self.cams[-1][0] if self.cams and self.cams[-1][1]==self.nav else None
        row=dict(event=self.nav,time=self.last_time,frame=frame,used=self.used.tolist(),
                 scale=scales.tolist(),energy=self.online.energy.tolist(),redundancy=self.online.dof.tolist(),
                 cm_active_priors=int(np.count_nonzero(tags==4)//6),
                 spin=None if self.current is None else self.current[1],
                 xi_spin=None if self.current not in self.X else self.X[self.current].x.tolist())
        print(json.dumps(row,allow_nan=False),file=self.logfile)
        if not np.all(scales>0):
            raise ArithmeticError(f"positive variance update undefined: {row}")


def install():
    """Leave the event loop unchanged. Hook physical sampling and subsequent insertion."""
    active=None
    class SpinSource(replay.SpinSource):
        def sample(self,spin):
            active.begin_spin(spin)
            return super().sample(spin)

    replay.SpinSource=SpinSource
    base_geometry=replay.firing_geometry
    def map_geometry(a,b,u,q,lever):
        key=active.current
        assert key is not None
        if key[1]>=2:
            twist=active.X[key]
            q,lever=twist.transform(q),twist.transform(lever)
            active.count["lidar_cm_fusion_pieces"]+=1
        # The first two spins have prior mean zero and no D2 tangent rows;
        # the frozen full-scan initializer and its map seed use nominal rays.
        return base_geometry(a,b,u,q,lever)
    replay.firing_geometry=map_geometry

    def make_graph(*args,**kwargs):
        nonlocal active
        active=SpinGraph(*args,**kwargs)
        return active
    return make_graph
