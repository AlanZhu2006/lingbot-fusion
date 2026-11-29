"""Additional dev integration for negative estimates with unresolved magnitudes."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lidar_corr"))
import numpy as np
from dev_common import PB,Trace,configure,guard,replay,save,vg
from token_field.stage3_loop.verify_inputs import candidates,S32,OQ02
from token_field.stage3_loop.verify_field import query_rays
from s35_integral import integrate
from s35_kernel import Grid,Likelihood
from s35_proposal import proposals
def run(session,ring):
    guard()
    assert len(list(PB.glob("dev_candidate_*.json")))==144
    rows=[];original={}
    for e in candidates(ring):
        if e["old_session"]!=session:continue
        tag=e["id"];rec=json.loads((PB/f"dev_candidate_{tag}.json").read_text())
        if not rec["dev_accept"] and not rec["dev_value_converged"]:
            rows.append(e);original[tag]=rec
    if not rows:return
    path,d=configure(session,ring);trace=Trace(path)
    with np.load(path) as archive:chart,old_pose,release=archive["camera0_from_initial_chart"],archive["map"],archive["map_release_t"]
    rays=query_rays(rows,ring)
    prior=json.loads((S32/f"oq01_A1_{ring}r.graph.json").read_text())
    covs={r["query"]:r["winner"]["cov"] for r in json.loads((OQ02/f"p2/{ring}r.queries.json").read_text())}
    finished=[]
    class Done(Exception):pass
    class Graph(vg.VarianceGraph):
        def __init__(self,*a):super().__init__(*a,path=trace)
        def retire(self,flush=False):
            k=self.cams[0][0] if len(self.cams)>8 else None
            super().retire(flush)
            for e in (e for e in rows if e["old"]==k):
                assert self.last_time==release[k]
                np.testing.assert_allclose(chart@self.mapped[k],old_pose[k],atol=1e-12,rtol=0)
                tag=e["id"];rec=original[tag];T=self.mapped[k]@e["T"];r=rays[tag]
                grid=Grid(self.field,T,r[0])
                try:
                    cov=np.array(prior["loop_cov_right"] if e["query_session"]=="oq01" else covs[e["query"]])
                    like=Likelihood(grid,T,r,cov,rec["dev_radial_sigma_m"])
                    seed=int.from_bytes(hashlib.sha256(("refine_"+tag).encode()).digest()[:3],"little")
                    mix,design=proposals(like,seed)
                    old=[(np.array(a),np.array(b)) for a,b in zip(rec["dev_proposal_centres"],rec["dev_proposal_cholesky"])]
                    out=integrate(like.score,mix+old,seed+101,len(r[2]),8)
                    save(PB/f"dev_refined_{tag}.json",dict(study="dev",id=tag,dev_verified_solves=trace.count,**design,**out))
                    print("dev refinement",tag,rec["dev_log_bf"],out["dev_log_bf"],out["dev_decision_stable"],out["dev_value_converged"],flush=True)
                finally:grid.close()
                finished.append(tag)
            if len(finished)==len(rows):raise Done
    replay.EventGraphMAP=Graph
    try:replay.replay("oq01",1,ring,inputs=d)
    except Done:pass
    assert len(finished)==len(rows)
if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]))
