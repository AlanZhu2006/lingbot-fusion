"""Evaluate only the pre-existing S3-0 withheld correspondences."""
import json
import sys
import cv2
import numpy as np
from scipy.stats import chi2
from prepare import unproject
from token_field.oq02.loops import Images
from token_field.stage3_loop.pnp import projection_and_jacobian
from token_surface.registration import split
from .verify_inputs import ART, OUT, RINGS, candidates, cpu, d2_path, save


def main(audit=False):
    cpu()
    images = Images()
    observations = {}
    for session, path in ART.items():
        with np.load(path / f"{session}_A1.npz") as f:
            observations[session] = f["depths"], f["Ks"].astype(float)
    records = []
    checks = []
    for r in RINGS:
        scales = {}
        for s in ART:
            with np.load(d2_path(s, r)) as f:
                scales[s] = np.exp(f["live_eta"])
        for row in candidates(r):
            s,i,q = row["old_session"],row["old"],row["query"]
            uv, old = images.match(row["query_session"], q, s, i)
            depth, Ks = observations[s]
            pix = np.rint(old).astype(int)
            z = depth[i, pix[:,1], pix[:,0]].astype(float) * scales[s][i]
            xyz = unproject(old, z, Ks[i])
            good = np.isfinite(xyz).all(1) & (z > 0)
            uv, xyz = uv[good], xyz[good]
            held = split(uv)
            assert held.sum() >= 5 and (~held).sum() >= 12
            expected, _ = projection_and_jacobian(xyz[held], np.array(row["T"]), Ks[i])
            residual = expected - uv[held]
            # The immutable S3-1 receipt stores training-inlier RSS/(2*n_inliers-6).
            # The held-out measurements estimate no pose or noise parameters.
            if audit:
                cv2.setRNGSeed(117)
                ok,rv,tv,idx=cv2.solvePnPRansac(xyz[~held],uv[~held],Ks[i],None,iterationsCount=350,
                    reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
                assert ok and len(idx)==row["inliers"]
                inv_pose=np.eye(4)
                inv_pose[:3,:3]=cv2.Rodrigues(rv)[0]
                inv_pose[:3,3]=tv.ravel()
                pose=np.linalg.inv(inv_pose)
                np.testing.assert_array_equal(pose,np.array(row["T"]))
                predicted,_=projection_and_jacobian(xyz[~held][idx.ravel()],pose,Ks[i])
                train=(predicted-uv[~held][idx.ravel()]).ravel()
                variance=float(train@train/(len(train)-6))
                assert variance==row["sigma2"]
                projected=cv2.projectPoints(xyz[held],rv,tv,Ks[i],None)[0].reshape(-1,2)
                np.testing.assert_allclose(projected-uv[held],residual,rtol=1e-10,atol=1e-8)
                checks.append(dict(study="dev",id=row["id"],fit_variance_recomputed=variance,
                                   held_projection_max_difference_px=float(abs(projected-uv[held]-residual).max())))
            h = int(held.sum())
            if row["query_session"] == "oq01": assert h == 36
            stat = float(np.sum(residual**2) / row["sigma2"])
            dof = 2*h
            critical = float(chi2.ppf(.99, dof))
            records.append(dict(study="dev", id=row["id"], ring=r, query_session=row["query_session"],
                                query=q, old_session=s, old=i, fit_inliers=row["inliers"],
                                fit_dof=2*row["inliers"]-6, sigma2_px2=row["sigma2"], held=h,
                                held_dof=dof, held_rss_px2=float(np.sum(residual**2)),
                                chi2=stat, critical=critical, accept=stat<critical))
    assert len(set(x["id"] for x in records)) == 180
    if audit:
        assert json.loads((OUT/"v2_dev.json").read_text())==records
        save(OUT/"v2_audit_dev.json",checks)
    else:
        save(OUT/"v2_dev.json", records)


if __name__ == "__main__":
    main("--audit" in sys.argv)
