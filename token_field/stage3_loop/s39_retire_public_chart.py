"""Observational D2 replay. Recover the Gaussian error law of adjacent retired cameras."""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import qr, solve_triangular
from s38_run import RUN, ROOT, d2_path, invT, guard, save
from dev_common import Trace, configure, replay, vg, eg
from token_field.stage1_diag.visual_factors import camera
from token_field.stage3_loop.s32_graph import camera_tangent
from token_field.stage3_loop.s32_pgo import adj

OUT=RUN/"s39-pgo-v3-dev-20261129"


def spans(keys, X):
    return dict(zip(keys,eg.slices([X[k] for k in keys])))


def project(A, G):
    """G (A^T A)^-1 G^T, without forming a normal-equation inverse."""
    scale=np.linalg.norm(A,axis=0)
    assert np.all(scale>0)
    R,piv=qr(A/scale,mode="r",pivoting=True,check_finite=False)
    U=solve_triangular(R[:len(scale)].T,(G/scale)[:,piv].T,lower=True,check_finite=False)
    return U.T@U


class Conditional:
    """Right-pose error of the frozen camera given the surviving D2 separator."""
    def __init__(self,key,graph):
        self.blocks={key:camera_tangent(graph.X[key],graph.ic)}
        self.refs={key:graph.X[key]}
        self.noise=np.zeros((6,6))

    def at(self,X):
        return {k:B@self.refs[k].local_jac(X[k]) for k,B in self.blocks.items()}

    def eliminate(self,graph,depart):
        if not self.blocks.keys() & set(depart):
            return
        used=[f for f in graph.factors if set(depart).intersection(f.keys)]
        keep=list(dict.fromkeys(k for f in used for k in f.keys if k not in depart))
        order=list(depart)+keep
        slices=spans(order,graph.X)
        A=eg.assemble(used,order,graph.X)[0][:,:-1]
        n=sum(graph.X[k].dim for k in depart)
        # D2 uses the same factors, weights, references and unpivoted QR to
        # marginalize these variables. The observer also keeps its upper rows.
        R=np.linalg.qr(A,mode="r")[:n]
        L=self.at(graph.X)
        D=np.column_stack([L.pop(k,np.zeros((6,graph.X[k].dim))) for k in depart])
        W=solve_triangular(R[:,:n].T,D.T,lower=True,check_finite=False).T
        self.noise+=W@W.T
        for k in keep:
            L[k]=L.get(k,0.)-W@R[:,slices[k]]
        self.blocks=L
        self.refs={k:graph.X[k] for k in L}


def extract(session,ring):
    path,data=configure(session,ring)
    with np.load(path) as z:
        expected,release,t,chart=z["map"],z["map_release_t"],z["t"],z["camera0_from_initial_chart"]
        known_live=z["live"]
    trace=Trace(path)
    poses=[];times=[];node_cov=[];cross=[];edge_cov=[];conditional_cov=[];older_updated=[]
    edge_Z=[];joint_min=[];mixed_min=[]

    class Extract(vg.VarianceGraph):
        def __init__(self,*a):
            super().__init__(*a,path=trace)
            self.previous=None

        def marginalize(self,depart):
            if self.previous is not None:
                self.previous.eliminate(self,depart)
            super().marginalize(depart)

        def retire(self,flush=False):
            exiting=list(self.cams) if flush else self.cams[:max(0,len(self.cams)-eg.CFG.cameras_in_lag)]
            if exiting:
                guard()
                keys=list(dict.fromkeys(k for f in self.factors for k in f.keys))
                A=eg.assemble(self.factors,keys,self.X)[0][:,:-1]
                blocks=spans(keys,self.X)
                for c,k,_ in exiting:
                    assert c==len(poses) and release[c]==self.last_time
                    pose=camera(self.X[k],self.ic).copy()
                    np.testing.assert_allclose(chart@pose,expected[c],rtol=0,atol=1e-12)
                    D=np.zeros((12,A.shape[1]))
                    D[6:,blocks[k]]=camera_tangent(self.X[k],self.ic)
                    if self.previous is not None:
                        for key,B in self.previous.at(self.X).items():
                            D[:6,blocks[key]]=B
                    V=project(A,D)
                    P=V[6:,6:]
                    if c:
                        # Use the published D2 chart for the edge mean, as in the graph input.
                        # The native-chart SE(3) inverse differs at world-coordinate roundoff.
                        Z=np.linalg.solve(chart@poses[-1],chart@pose)
                        np.testing.assert_allclose(Z,invT(poses[-1])@pose,rtol=0,atol=3e-12)
                        J=-adj(invT(Z))
                        C=V[:6,6:]
                        previous_at_current=V[:6,:6]+self.previous.noise
                        # Save the separate-horizon construction for auditing only:
                        # different nonlinear fits and VCE weights need not define one law.
                        joint=np.block([[node_cov[-1],C],[C.T,P]])
                        G=np.column_stack([J,np.eye(6)])
                        S=G@joint@G.T
                        S=(S+S.T)/2
                        mixed_min.append(np.linalg.eigvalsh(joint)[0])
                        edge_Z.append(Z);edge_cov.append(S);cross.append(C)
                        older_updated.append(previous_at_current)
                        cond=J@self.previous.noise@J.T+project(A,J@D[:6]+D[6:])
                        edge_joint=np.block([[previous_at_current,C],[C.T,P]])
                        np.testing.assert_allclose(G@edge_joint@G.T,cond,rtol=1e-8,atol=1e-12)
                        joint_min.append(np.linalg.eigvalsh(edge_joint)[0])
                        np.linalg.cholesky(cond)
                        conditional_cov.append(cond)
                        if flush and c!=exiting[0][0]:
                            np.testing.assert_allclose(S,cond,rtol=1e-8,atol=1e-12)
                    poses.append(pose);times.append(self.last_time);node_cov.append(P)
                    self.previous=Conditional(k,self)
            super().retire(flush)

    replay.EventGraphMAP=Extract
    result,summary=replay.replay("oq01",1,ring,inputs=data)
    trace.complete()
    for k,v in (("map",expected),("live",known_live),("map_release_t",release)):
        np.testing.assert_array_equal(result[k],v)
    np.testing.assert_array_equal(chart@np.array(poses),expected)
    np.testing.assert_array_equal(times,release)
    np.testing.assert_allclose(edge_Z,np.linalg.solve(expected[:-1],expected[1:]),rtol=0,atol=2e-13)
    guard()
    dest=OUT/f"dev_lag_{session}_{ring}r.npz"
    with dest.open("xb") as f:
        np.savez_compressed(f,t=t,retired_t=release,map=expected,Z=edge_Z,cov=conditional_cov,
                pose_cov=node_cov,old_new_cross=cross,old_smoothed_at_new_retirement=older_updated,
                cov_mixed_horizons_audit=edge_cov,joint_min_eigenvalue=joint_min,
                mixed_joint_min_eigenvalue=mixed_min)
    save(OUT/f"dev_lag_{session}_{ring}r_check.json",
         dict(study="dev",route=session,ring=ring,windows=trace.count,nodes=len(poses),edges=len(edge_Z),
              min_joint_eigenvalue=float(min(joint_min)),min_edge_eigenvalue=float(np.linalg.eigvalsh(conditional_cov).min()),
              map_live_retirement_clocks_exact=True))
    print("dev lag extraction",session,ring,len(poses),"windows",trace.count,"min joint",min(joint_min),flush=True)


if __name__=="__main__":extract(sys.argv[1],int(sys.argv[2]))
