"""Independent checks of graph Jacobians, covariance projection and the cycle solve."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from token_field.stage3_loop.s32_pgo import exp6,log6,invT,adj,jright,step,solve
from token_field.stage3_loop.s32_graph import relative_covariance,camera_tangent
from token_field.stage1_diag.preintegration import Node
from token_field.stage1_diag.visual_factors import camera


def main():
    rng=np.random.default_rng(32)
    x=rng.normal(size=(12,6))*.16
    T=exp6(x)
    np.testing.assert_allclose(log6(T),x,atol=1e-14)
    np.testing.assert_allclose(invT(T)@T,np.broadcast_to(np.eye(4),T.shape),atol=1e-14)
    eye=np.eye(6); h=1e-6
    J=np.stack([(log6(invT(T)@exp6(x+h*v))-log6(invT(T)@exp6(x-h*v)))/(2*h) for v in eye],axis=-1)
    np.testing.assert_allclose(jright(x),J,atol=5e-9)
    A=rng.normal(size=(88,32))
    G=rng.normal(size=(6,32))
    np.testing.assert_allclose(relative_covariance(A,G),G@np.linalg.solve(A.T@A,G.T),atol=1e-12)
    node=Node(T[0,:3,:3],np.r_[T[0,:3,3],np.zeros(9)])
    ic=T[3]
    nom=camera(node,ic)
    J=np.stack([(log6(invT(nom)@camera(node.plus(h*v),ic))-log6(invT(nom)@camera(node.plus(-h*v),ic)))/(2*h) for v in np.eye(node.dim)],axis=-1)
    np.testing.assert_allclose(camera_tangent(node,ic),J,atol=1e-9)
    anchor=2
    Z=np.concatenate([invT(T[:-1])@T[1:],(invT(T[anchor])@T[-1])[None]])@exp6(x*.5)
    f=rng.normal(size=(len(Z),6,6))
    cov=f@f.transpose(0,2,1)+np.eye(6)
    delta,_=step(T,Z,cov,anchor)
    pairs=[(i,i+1) for i in range(len(T)-1)]+[(anchor,len(T)-1)]
    mat=[]; rhs=[]
    for z,c,(i,j) in zip(Z,cov,pairs):
        rel=invT(T[i])@T[j]; e=log6(invT(z)@rel)
        jr=np.linalg.inv(jright(e)); D=np.zeros((6,6*len(T)))
        D[:,6*i:6*i+6]=-jr@adj(invT(rel)); D[:,6*j:6*j+6]=jr
        L=np.linalg.cholesky(c); s=np.linalg.solve(L,e)
        w=np.sqrt(10/(4+s@s))
        mat.append(w*np.linalg.solve(L,D[:,6:])); rhs.append(-w*s)
    direct=np.linalg.lstsq(np.vstack(mat),np.concatenate(rhs),rcond=None)[0]
    np.testing.assert_allclose(delta[1:].ravel(),direct,atol=1e-11)
    out,rec=solve(T,Z,cov,anchor)
    assert rec['objective_final']<rec['objective_initial'] and np.array_equal(out[0],T[0])
    print("Verified SE(3) derivatives, QR projection, optical pose Jacobian, full dense GN equivalence and objective decrease.")

if __name__=="__main__":
    main()
