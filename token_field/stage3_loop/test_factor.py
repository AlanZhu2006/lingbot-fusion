"""CPU finite differences in the exact PnP and D2 optical factor coordinates."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.spatial.transform import Rotation
from token_field.stage3_loop.pnp import projection_and_jacobian
from token_field.stage3_loop.loop_graph import FixedCameraFactor
from token_field.stage1_diag.preintegration import Node


def main():
    rng=np.random.default_rng(191)
    R=Rotation.from_rotvec([.4,-.1,.3]).as_matrix()
    z=np.eye(4); z[:3,:3]=R; z[:3,3]=[.5,.1,-.2]
    K=np.array([[260.,0,255.5],[0,257.,143.5],[0,0,1.]])
    cam=rng.normal(size=(40,3)); cam[:,2]=rng.uniform(2,8,len(cam))
    xyz=cam@R.T+z[:3,3]
    uv,J=projection_and_jacobian(xyz,z,K)
    h=1.e-6; eye=np.eye(6)
    def project(step):
        pose=z.copy()
        pose[:3,:3]=R@Rotation.from_rotvec(step[:3]).as_matrix()
        pose[:3,3]+=step[3:]
        X=(xyz-pose[:3,3])@pose[:3,:3]
        hp=X@K.T
        return (hp[:,:2]/hp[:,2,None]).ravel()
    numerical=np.stack([(project(h*e)-project(-h*e))/(2*h) for e in eye],axis=1)
    np.testing.assert_allclose(J,numerical,atol=1e-7,rtol=1e-7)
    np.testing.assert_allclose(uv.ravel(),project(np.zeros(6)),atol=1e-12)
    old=z.copy()
    ic=np.eye(4); ic[:3,:3]=Rotation.from_rotvec([.1,.2,-.3]).as_matrix(); ic[:3,3]=[-.1,.08,.3]
    body=old@z@np.linalg.inv(ic)
    node=Node(body[:3,:3],np.r_[body[:3,3],np.zeros(9)])
    f=FixedCameraFactor(10,old,ic,z,np.eye(6))
    np.testing.assert_allclose(f.rows(node)[0],0,atol=1e-12)
    node=node.plus(np.r_[.01,.03,-.04,.1,-.05,.2,np.zeros(9)])
    num=np.stack([(f.rows(node.plus(h*e))[0]-f.rows(node.plus(-h*e))[0])/(2*h) for e in np.eye(node.dim)],axis=1)
    np.testing.assert_allclose(f.rows(node)[1][0],num,atol=1e-8,rtol=1e-7)
    print("Independent projection, mixed-chart reprojection Jacobian and fixed-anchor graph Jacobian passed; max reprojection derivative error",abs(J-numerical).max())

if __name__=="__main__": main()
