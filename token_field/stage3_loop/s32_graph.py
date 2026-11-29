"""Publication-time covariance export and a movable world anchor for native D2."""
import json
import numpy as np
from scipy.linalg import qr,solve_triangular
from token_field.stage1_diag.preintegration import Node
from token_field.stage1_diag.visual_factors import camera
from token_field.stage1_diag.vce_graph import VarianceGraph
from .pnp import ANCHOR,QUERY,measure
from .s32_pgo import adj,invT,skew,solve


def camera_tangent(node,ic):
    """Right camera increments from D2 right body rotation + world position."""
    R=ic[:3,:3]; M=np.zeros((6,3+len(node.x)))
    M[:3,:3]=R.T
    M[3:,:3]=-R.T@skew(ic[:3,3])
    M[3:,3:6]=(node.R@R).T
    return M[:,6*node.fixed_pose:]


def relative_covariance(A,G):
    # Eliminate all lag coordinates with the same square-root normal model.
    # Column scaling and pivoting change the linear algebra chart only.
    norms=np.linalg.norm(A,axis=0)
    if np.any(norms==0): raise ArithmeticError("unobservable D2 column")
    (R,piv)=qr(A/norms,mode="r",pivoting=True,check_finite=False)
    R=R[:len(norms)]
    projected=solve_triangular(R.T,(G/norms)[:,piv].T,lower=True,check_finite=False)
    cov=projected.T@projected
    np.linalg.cholesky(cov)
    return cov


def nav_transform(Q,vector):
    v=vector.copy()
    if len(v):
        v[:3]=Q[:3,:3]@v[:3]
        v[9:]=Q[:3,:3]@v[9:]
    return v


class WorldWindow:
    """Global navigation window backed by an unchanged, local D2 submap.

    The optimizer, FEJ priors, gravity parameters and voxel lattice all use
    the same local chart. A movable submap anchor exposes their world chart
    without resampling the field or relinearizing any sensor factor.
    """
    def __init__(self,Q):
        self.Q=Q.copy()
        self.nodes={}

    def refresh(self,graph):
        Q=self.Q; R=Q[:3,:3]
        self.nodes={}
        for k,node in graph.X.items():
            if isinstance(node,Node):
                v=node.x.copy()
                v[:3]=R@node.p+Q[:3,3]
                v[3:6]=R@node.v
                self.nodes[k]=Node(R@node.R,v,node.fixed_pose)
        self.g=R@graph.gravity(graph.X["g"])[0]

    def nav(self,k):
        node=self.nodes[k]
        return np.r_[node.v,node.bg,node.ba,self.g]


class ReanchorGraph(VarianceGraph):
    def __init__(self,*args,destination,label,**kwargs):
        super().__init__(*args,**kwargs)
        self.destination=destination; self.label=label
        self.base_observe=self.online.observe
        self.online.observe=self.capture_design
        self.odom=[]; self.covs=[]; self.raw_live=[]; self.raw_nav=[]
        self.world=None
        self.corrected={}; self.corrected_nav={}
        self.loop_count=0

    def capture_design(self,A,r,groups,used):
        # This is the very design D2 supplies to its VCE observer after the
        # nonlinear solve, with the in-use IRLS, VCE and historical QR priors.
        if len(self.cams)>1 and self.cams[-1][1]==self.nav:
            frame,k,_=self.cams[-1]; _,prev,_=self.cams[-2]
            assert frame==len(self.odom)+1==len(self.raw_live)
            current=camera(self.X[k],self.ic)
            Z=invT(self.raw_live[-1])@current
            keys=list(dict.fromkeys(key for f in self.factors for key in f.keys))
            col=np.cumsum([0]+[self.X[key].dim for key in keys])
            assert col[-1]==A.shape[1]
            G=np.zeros((6,A.shape[1]))
            for key,B in [(prev,-adj(invT(Z))@camera_tangent(self.X[prev],self.ic)),
                          (k,camera_tangent(self.X[k],self.ic))]:
                i=keys.index(key); G[:,col[i]:col[i+1]]=B
            self.odom.append(Z)
            self.covs.append(relative_covariance(A,G))
        return self.base_observe(A,r,groups,used)

    def exposure(self,k,c,t,measurement,depth,K,conf):
        super().exposure(k,c,t,measurement,depth,K,conf)
        if c==ANCHOR:
            self.old_depth=depth.copy(); self.old_K=K.astype(float).copy()
        if c==QUERY:
            assert self.world is None and len(self.raw_live)==QUERY
            self.loop_pose,_,self.pnp=measure(self.old_depth,np.exp(self.live_eta[ANCHOR]),self.old_K)
            # S3-1 camera residual has translation in old-camera axes.
            convert=np.eye(6); convert[3:,3:]=self.loop_pose[:3,:3].T
            self.loop_cov=convert@self.pnp["covariance"]@convert.T
            self.loop_count+=1

    def activate(self):
        assert self.loop_count==1 and len(self.raw_live)==301 and len(self.odom)==300
        Z=np.array([*self.odom,self.loop_pose]); cov=np.array([*self.covs,self.loop_cov])
        native=np.array(self.raw_live)
        optimized,info=solve(native,Z,cov,ANCHOR)
        Q=optimized[-1]@invT(native[-1])
        self.world=WorldWindow(Q)
        self.world.refresh(self)
        ids=sorted(self.world.nodes)
        def state(n):
            return np.r_[n.R.ravel(),n.x]
        local=np.stack([state(self.X[k]) for k in ids])
        world=np.stack([state(self.world.nodes[k]) for k in ids])
        np.savez_compressed(self.destination/(self.label+".boundary.npz"),
            node_ids=ids,active_cameras=[(c,k) for c,k,_ in self.cams],local=local,world=world,
            local_g=self.gravity(self.X["g"])[0],world_g=self.world.g,native_history=native,
            optimized_history=optimized,Q=Q)
        for i,P in enumerate(optimized):
            self.corrected[i]=P
            self.corrected_nav[i]=nav_transform(P@invT(native[i]),self.raw_nav[i])
        self.receipt=dict(solve_frame=QUERY,solves=1,insertions=1,root=0,history_nodes=len(native),
              graph_edges=len(Z),old=ANCHOR,current=QUERY,Q=Q.tolist(),loop_pose=self.loop_pose.tolist(),
              loop_cov_right=self.loop_cov.tolist(),active_navigation_nodes=ids,
              active_cameras=[c for c,k,z in self.cams],pnp=self.pnp,gn=info)

    def optimize(self,spin_only=False):
        super().optimize(spin_only)
        if self.world is not None:
            self.world.refresh(self)

    def marginalize(self,depart):
        super().marginalize(depart)
        if self.world is not None:
            for key in depart: self.world.nodes.pop(key,None)

    def publish(self,items):
        super().publish(items)
        for c,k,z in items:
            assert c==len(self.raw_live)
            self.raw_live.append(self.live[c].copy())
            self.raw_nav.append(self.nav_live[c].copy())
            if c==QUERY: self.activate()
            if self.world is not None:
                self.live[c]=camera(self.world.nodes[k],self.ic)
                self.nav_live[c]=self.world.nav(k)
                if c>QUERY:
                    self.corrected[c]=self.live[c].copy()
                    self.corrected_nav[c]=self.nav_live[c].copy()

    def retire(self,flush=False):
        super().retire(flush)
        if flush:
            assert self.loop_count==1 and len(self.corrected)==352 and len(self.covs)==351
            self.mapped=dict(self.corrected)
            self.nav_map=dict(self.corrected_nav)
            self.map_eta=dict(self.live_eta)
            self.receipt.update(final_nodes=len(self.raw_live),final_odom_edges=len(self.odom))
            with (self.destination/(self.label+".graph.json")).open("x") as f:
                json.dump(self.receipt,f,indent=2,allow_nan=False)
            np.savez_compressed(self.destination/(self.label+".odom.npz"),cov=self.covs,Z=self.odom,
                                native_live=self.raw_live,native_nav=self.raw_nav)
