"""Shared-pose dev verifier at exact D2 field retirement, without evaluator labels."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lidar_corr"))
import hashlib,json
import numpy as np
from dev_common import PB,RUN,guard,save,configure,Trace,replay,vg
from token_field.stage3_loop.verify_inputs import candidates,OQ02,S32
from token_field.stage3_loop.verify_field import query_rays
from s35_kernel import Grid,Likelihood,terms
from s35_integral import integrate
from s35_proposal import proposals
from s35_certificate import lower_bound

def certificate(field,T,r,cov,sigma,result,seed):
    grid=Grid(field,T,r[0])
    try:
        like=Likelihood(grid,T,r,cov,sigma)
        mixture=[(np.array(mu),np.array(L)) for mu,L in zip(result["dev_proposal_centres"],result["dev_proposal_cholesky"])]
        return dict(id=result["id"],**lower_bound(like.score,mixture,seed))
    finally:grid.close()

def evaluate(field,T,rays,cov,sigma,record,base,seed,power):
    grid=Grid(field,T,rays[0]);zero=np.zeros(6)
    try:
        like=Likelihood(grid,T,rays,cov,sigma)
        _,o,d,r,p,free=like.geometry(zero,slice(None))
        old=terms(p,free,r,rays[-1]["sigma_rho_m"]).sum()
        assert len(r)==base["n_rays"] and np.isfinite(p).sum()==base["predicted_crossings"]
        np.testing.assert_allclose(old,base["total_log_bf"],atol=1e-7,rtol=0)
        # Independently verify the full shifted crossing and free-space outputs on a ray subset.
        ids=np.arange(0,len(r),max(1,len(r)//120))
        x=np.random.default_rng(seed).normal(size=6)
        _,oo,dd,rr,pp,ff=like.geometry(x,ids)
        ref=grid.original.cast_rays(oo,dd)
        np.testing.assert_array_equal(pp,ref)
        v,_,supported,_=field.eval_value_and_grad(oo+dd*rr[:,None])
        np.testing.assert_array_equal(ff,(~np.isfinite(ref))&supported&(v>field.h))
        mix,design=proposals(like,seed)
        out=integrate(like.score,mix,seed+101,len(r),power)
        return dict(**record,dev_n_rays=len(r),dev_radial_sigma_m=sigma,dev_old_sigma_m=rays[-1]["sigma_rho_m"],
                    dev_archived_sigma_point_bf=float(old),dev_radial_point_bf=float(terms(p,free,r,sigma).sum()),
                    dev_grid_fallbacks=grid.fallbacks,**design,**out)
    finally:grid.close()

def run(session,ring,power=5):
    guard()
    rows=[e for e in candidates(ring) if e["old_session"]==session]
    verification=PB/f"dev_verified_{session}_{ring}.json"
    if verification.exists():
        record=json.loads(verification.read_text())
        assert set(record["dev_candidates"])=={e["id"] for e in rows}
        if all((PB/f"dev_{kind}_{e['id']}.json").exists() for e in rows for kind in ("candidate","certificate")):
            return
    path,d=configure(session,ring);trace=Trace(path)
    with np.load(path) as z:chart,old_pose,release=z["camera0_from_initial_chart"],z["map"],z["map_release_t"]
    rays=query_rays(rows,ring)
    old_results=json.loads((RUN/"s34-verify-dev-20261129"/f"v1_dev_{session}_{ring}r.json").read_text())
    baseline={r["id"]:r for r in old_results}
    radial={}
    for s in {e["query_session"] for e in rows}:
        radial[s]=json.loads((PB/f"dev_radial_{s}_{ring}.json").read_text())["dev_queries"]
    prev=json.loads((S32/f"oq01_A1_{ring}r.graph.json").read_text())
    covs={r["query"]:r["winner"]["cov"] for r in json.loads((OQ02/f"p2/{ring}r.queries.json").read_text())}
    class Done(Exception):pass
    finished=[]
    class Graph(vg.VarianceGraph):
        def __init__(self,*a):super().__init__(*a,path=trace)
        def retire(self,flush=False):
            k=self.cams[0][0] if len(self.cams)>8 else None
            super().retire(flush)
            for e in (e for e in rows if e["old"]==k):
                tag=e["id"]; query=e["query_session"]; r=rays[tag]
                assert self.last_time==release[k]
                np.testing.assert_allclose(chart@self.mapped[k],old_pose[k],atol=1e-12,rtol=0)
                dest=PB/f"dev_candidate_{tag}.json"
                cert=PB/f"dev_certificate_{tag}.json"
                if not dest.exists() or not cert.exists():
                    cal=radial[query][str(r[-1]["scan"])]
                    assert cal["dev_latest_spin"]<r[-1]["scan"]
                    cov=np.array(prev["loop_cov_right"] if query=="oq01" else covs[e["query"]])
                    rec=dict(study="dev",id=tag,dev_rings=ring,field_session=session,query_session=query,
                             dev_query_spin=r[-1]["scan"],dev_old_keyframe=k,dev_query_frame=e["query"],
                             dev_prior_calibration=cal,dev_seal_verified_solves=trace.count)
                    seed=int.from_bytes(hashlib.sha256(tag.encode()).digest()[:3],"little")
                    T=self.mapped[k]@e["T"]
                    if not dest.exists():
                        result=evaluate(self.field,T,r,cov,cal["dev_sigma_rho_m"],rec,baseline[tag],seed,power)
                        save(dest,result)
                        print("dev M3",tag,round(result["dev_log_bf"],2),"stable",result["dev_decision_stable"],"converged",result["dev_value_converged"],flush=True)
                    if not cert.exists():
                        result=json.loads(dest.read_text())
                        save(cert,certificate(self.field,T,r,cov,cal["dev_sigma_rho_m"],result,seed))
                finished.append(tag)
            if len(finished)==len(rows):raise Done
    replay.EventGraphMAP=Graph
    try:replay.replay("oq01",1,ring,inputs=d)
    except Done:pass
    assert set(finished)==set(baseline)
    record=dict(study="dev",dev_candidates=finished,dev_verified_solves=trace.count)
    if verification.exists():
        assert json.loads(verification.read_text())==record
    else:save(verification,record)
if __name__=="__main__":
    import fcntl
    session,ring=sys.argv[1],int(sys.argv[2])
    with (PB/f"dev_radial_{session}_{ring}.json").open("rb") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        run(session,ring)
