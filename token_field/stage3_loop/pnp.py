"""S3-0 CPU matcher and fixed PnP solve, retaining inliers for GN covariance."""
import tarfile
import cv2
import numpy as np
from late_loop.visits import Route
from prepare import unproject
from token_surface.registration import split
from .integrity import RGB

ANCHOR=36
QUERY=300


class PairImages(Route):
    def __init__(self, tar):
        self.tar=tar
        self.det=cv2.SIFT_create(nfeatures=1100)

    def image(self,cam,i):
        assert cam==0 and i in (ANCHOR,QUERY)
        raw=np.frombuffer(self.tar.extractfile(f"{i:04d}.png").read(),np.uint8)
        return cv2.cvtColor(cv2.imdecode(raw,cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)


def projection_and_jacobian(xyz,pose,K):
    """T_old,current perturbed by [right camera rotation, old-axis translation]."""
    R=pose[:3,:3]
    X=(xyz-pose[:3,3])@R
    homogeneous=X@K.T
    uv=homogeneous[:,:2]/homogeneous[:,2,None]
    dpi=(K[None,:2,:]-uv[:,:,None]*K[2,:])/homogeneous[:,2,None,None]
    cross=np.zeros((len(X),3,3))
    x,y,z=X.T
    cross[:,0,1]=-z; cross[:,0,2]=y
    cross[:,1,0]=z; cross[:,1,2]=-x
    cross[:,2,0]=-y; cross[:,2,1]=x
    J=np.concatenate((dpi@cross,dpi@(-R.T)),axis=2)
    return uv,J.reshape(-1,6)


def measure(depth,scale,K):
    cv2.setNumThreads(1)
    with tarfile.open(RGB) as f:
        now,old=PairImages(f).match(0,QUERY,0,ANCHOR)
    rounded=np.rint(old).astype(int)
    z=depth[rounded[:,1],rounded[:,0]].astype(np.float64)*scale
    xyz=unproject(old,z,K)
    good=np.isfinite(xyz).all(1)&(z>0)
    xyz,now=xyz[good],now[good]
    held=split(now)
    if sum(~held)<12 or sum(held)<5:
        raise ValueError("S3-0 split has insufficient PnP support")
    fit_xyz,fit_uv=xyz[~held],now[~held]
    cv2.setRNGSeed(117)
    ok,r,t,ids=cv2.solvePnPRansac(fit_xyz,fit_uv,K,None,iterationsCount=350,
                                  reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ids is None or len(ids)<12:
        raise ValueError("Fixed EPNP solve failed")
    current_from_old=np.eye(4)
    current_from_old[:3,:3]=cv2.Rodrigues(r)[0]
    current_from_old[:3,3]=t[:,0]
    pose=np.linalg.inv(current_from_old)
    ids=ids.ravel()
    uv,J=projection_and_jacobian(fit_xyz[ids],pose,K)
    residual=(uv-fit_uv[ids]).ravel()
    dof=len(residual)-6
    sigma2=float(residual@residual/dof)
    info=J.T@J
    if np.linalg.matrix_rank(J)!=6 or sigma2<=0:
        raise ValueError("Cannot identify the six-dimensional PnP covariance")
    cov=np.linalg.solve(info,np.eye(6))*sigma2
    cov=(cov+cov.T)/2
    W=np.linalg.solve(np.linalg.cholesky(cov),np.eye(6))
    hold=cv2.projectPoints(xyz[held],r,t,K,None)[0].reshape(-1,2)-now[held]
    record=dict(matches=len(old),fit=len(fit_uv),held=int(sum(held)),inliers=len(ids),
          held_median_px=float(np.median(np.linalg.norm(hold,axis=1))),dof=dof,
          scale_m_per_unit=float(scale),sigma2_px2=sigma2,rank=6,
          T_old_current=pose.tolist(),covariance=cov.tolist(),whitener=W.tolist(),
          projection_J=J.tolist(),inlier_residual_px=residual.tolist(),
          inliers_in_fit=ids.tolist(),condition_J=float(np.linalg.cond(J)))
    return pose,W,record
