"""Two-spin velocity likelihood with a common velocity in both firing-time models."""
import numpy as np
from scipy.spatial import cKDTree


def velocity_map(x0, t0, ring0, x1, t1, sigma, covariance):
    """x0,x1 are IMU-integrated world endpoints at zero initial velocity.

    x(t;v0) = x(t;0) + (t-t_anchor)*v0. Corresponding surface
    neighborhoods have the same mean world position. A local Gaussian
    accounts for the spatial extent of a patch in all three directions.
    """
    if not len(x0) or not len(x1):
        return np.zeros(3), covariance.copy()
    sel = np.linspace(0, len(x1)-1, min(len(x1), 5000), dtype=int)
    x1, t1 = x1[sel], t1[sel]
    precision = np.linalg.inv(covariance)
    v = np.zeros(3)
    rings, channels = np.unique(ring0, return_inverse=True)
    indices = [np.flatnonzero(channels == k) for k in range(len(rings))]
    for _ in range(12):
        ref = x0 + t0[:, None]*v
        qry = x1 + t1[:, None]*v
        _, nearest = cKDTree(ref).query(qry)
        # A ring traces a curve, not a surface patch. Use local returns from
        # both angular sampling directions to estimate the patch covariance.
        mid = channels[nearest]
        patch_indices = np.empty((len(qry), 3, 3), dtype=int)
        for offset in (-1, 0, 1):
            channel = np.clip(mid + offset, 0, len(rings)-1)
            for k in np.unique(channel):
                ids = indices[k]
                use = np.flatnonzero(channel == k)
                _, near = cKDTree(ref[ids]).query(qry[use], k=min(3,len(ids)))
                local = np.reshape(near, (len(use), -1))
                patch_indices[use, offset+1] = ids[local[:, np.minimum(np.arange(3), local.shape[1]-1)]]
        patch = ref[patch_indices.reshape(len(qry),9)]
        offsets = patch - patch.mean(1)[:,None,:]
        cov = offsets.transpose(0, 2, 1) @ offsets / 8 + (2*sigma**2)*np.eye(3)
        inv = np.linalg.inv(cov)
        residual = qry-ref[nearest]
        # One multivariate Student-t observation per distinct sampled patch.
        mahal = np.einsum('ni,nij,nj->n', residual, inv, residual)
        _, group, count = np.unique(nearest,return_inverse=True,return_counts=True)
        inv *= (7 / (4 + mahal) / count[group])[:, None, None]
        dt = t1 - t0[nearest]
        H = precision + np.einsum('n,nij->ij', dt**2, inv)
        grad = precision @ v + np.einsum('n,nij,nj->i',dt,inv,residual)
        step = np.linalg.solve(H, grad)
        v -= step
        if np.linalg.norm(step) < 1e-6:
            break
    return v, np.linalg.inv(H)
