"""Create D, clip and fixed PnP measurements before scoring any query.

Metric baselines come from a frozen old-record sidecar. The solver uses only
RGB, old geometry, intrinsics and that sidecar.
"""
from functools import lru_cache
import cv2
import numpy as np
from late_loop.visits import Route
from prepare import unproject
from token_surface.registration import split
from .s30_io import OUT,ARCH,OQ_D2,read,write,poses,baseline,EVENTS
from .s30_probe import Images
from .probe import K_RECT,cover_resize_with_K


class Matcher(Route):
    def __init__(self):
        self.images=Images()
        self.det=cv2.SIFT_create(nfeatures=1100)

    def image(self,s,i):
        return self.images.get(s,i)


def fixed_pnp(uv,old,depth,scale,K):
    """loop_backend.loop_candidate's split, PnP and inlier minimum, in isolation."""
    rounded=np.rint(old).astype(int)
    z=depth[rounded[:,1],rounded[:,0]].astype(np.float64)*scale
    xyz=unproject(old,z,K)
    good=np.isfinite(xyz).all(1)&(z>0)
    xyz,uv=xyz[good],uv[good]
    held=split(uv)
    info=dict(matches=len(old),finite=len(uv),fit=int(sum(~held)),held=int(sum(held)),
              inliers=0,held_median_px=None)
    if not len(old): return None,"no_matches",info
    if sum(~held)<12 or sum(held)<5: return None,"insufficient_split_support",info
    cv2.setRNGSeed(117)
    ok,r,t,ids=cv2.solvePnPRansac(xyz[~held],uv[~held],K,None,iterationsCount=350,
                                  reprojectionError=2.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    info["inliers"]=0 if ids is None else len(ids)
    if not ok or ids is None or len(ids)<12: return None,"pnp_inliers",info
    x=np.eye(4); x[:3,:3]=cv2.Rodrigues(r)[0]; x[:3,3]=t[:,0]
    proj=cv2.projectPoints(xyz[held],r,t,K,None)[0].reshape(-1,2)
    info["held_median_px"]=float(np.median(np.linalg.norm(proj-uv[held],axis=1)))
    return np.linalg.inv(x),None,info


def packed(q,arm,refs,x,bpred,scale,why=None,**extra):
    return dict(id=q["id"],arm=arm,refs=refs,T=None if x is None else x.tolist(),
                predicted_old_rms=bpred,metres_per_unit=scale,failure=why,**extra)


def measure():
    qlist=read(OUT/"queries.json"); query={q["id"]:q for q in qlist}
    plan=read(OUT/"schedule.json")
    metrics=read(OUT/"old_metric_records.json")
    d={e:poses(e) for e in EVENTS}
    meta=Images().meta
    cv2.setNumThreads(1)
    matcher=Matcher(); predictions=[]; support={}; cache={}
    geo={(r["session"],tuple(r["refs"])):r["key"] for r in plan["geometry"]}
    K_h=cover_resize_with_K(np.zeros((280,504,3),np.uint8),K_RECT,(512,288))[1].astype(float)
    with np.load(ARCH) as f:
        oq_depth=f["depths"]; oq_pose=f["poses_c2w"].astype(float); oq_K=f["Ks"].astype(float)
    @lru_cache(None)
    def old_geo(s,refs):
        if s=="OQ01": return oq_depth[refs[-1]],baseline(oq_pose[list(refs)]),oq_K[refs[-1]]
        with np.load(OUT/"geometry"/(geo[(s,refs)]+".npz")) as f:
            return f["depth"],baseline(f["poses"].astype(float)),K_h
    for q in qlist:
        if q["refs"] is None:
            predictions.extend(packed(q,a,None,None,None,None,"no_address") for a in ("D","joint","PnP"))
    for row in plan["rows"]:
        q=query[row["id"]]; refs=row["refs"]; arm=row["arm"]
        a,b=q["old_session"],q["query_session"]; t=q["t"]; e=q["event"]
        # A contiguous control uses one session on both sides.
        end=t+(meta[a]["frames"] if a!=b else 0)
        metric=metrics[e+":"+a+":"+",".join(map(str,refs))]
        bm=metric["old_rms_m"]
        ref_and_current=np.load(OUT/"clips"/(row["clip"]+".npy"))[row["slots"]].astype(float)
        bh=baseline(ref_and_current[:4])
        rel=np.linalg.inv(ref_and_current[3])@ref_and_current[4]
        predictions.append(packed(q,arm,refs,rel,bh,bm/bh if bh>0 else None,clip=row["clip"]))
        if arm not in ("joint","wrong"): continue
        suffix="" if arm=="joint" else "_wrong"
        pp=d[e]
        bp=baseline(pp[refs])
        predictions.append(packed(q,"D"+suffix,refs,np.linalg.inv(pp[refs[-1]])@pp[end],
                                  bp,bm/bp if bp>0 else None))
        k=(a,tuple(refs),b,t,bm)
        if k not in cache:
            dep,bg,K=old_geo(a,tuple(refs))
            uv,old=matcher.match(b,t,a,refs[-1])
            counts=[len(matcher.match(b,t,a,i)[0]) for i in refs]
            if bg>0 and bm>0:
                x,why,info=fixed_pnp(uv,old,dep,bm/bg,K)
                info["depth_scale_m_per_unit"]=bm/bg
            else:
                x,why,info=None,"degenerate_old_geometry",dict(matches=len(uv))
            cache[k]=(x,why,info,counts)
        x,why,info,counts=cache[k]
        support[q["id"]+suffix]=counts
        predictions.append(packed(q,"PnP"+suffix,refs,x,bm,1.,why,solver=info))
    write(OUT/"predictions.json",predictions)
    write(OUT/"image_support.json",support)
    print("sealed",len(predictions),"predictions;",len(cache),"distinct PnP problems",flush=True)


if __name__=="__main__":
    measure()
