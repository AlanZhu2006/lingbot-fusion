"""Independent dev sign check for unresolved positive integrals, after prediction freeze."""
import hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"lidar_corr"))
import numpy as np
from scipy.special import ndtri,logsumexp
from scipy.linalg import solve_triangular
from scipy.stats import beta,qmc
from dev_common import PB,Trace,configure,replay,save,vg
from token_field.stage3_loop.verify_inputs import candidates,OQ02,S32
from token_field.stage3_loop.verify_field import query_rays
from s35_kernel import Grid,Likelihood
def resolve(like,old,new,tag):
    seed=int.from_bytes(hashlib.sha256(("refine_"+tag).encode()).digest()[:3],"little")+101
    mix=[(np.array(a),np.array(b)) for obj in (new,old) for a,b in zip(obj["dev_proposal_centres"],obj["dev_proposal_cholesky"])]
    n=new["dev_quadrature"][-1]["dev_evaluations"]//(2*len(mix))
    peaks=[]
    for rep in range(2):
        xs=np.stack([ndtri(qmc.Sobol(6,scramble=True,seed=seed+100*rep+j).random_base2(int(np.log2(n))))@L.T+m for j,(m,L) in enumerate(mix)],axis=1).reshape(-1,6)
        components=[]
        for mu,L in mix:
            d=solve_triangular(L,(xs-mu).T,lower=True).T
            components.append(-.5*(d*d).sum(1)-np.log(np.diag(L)).sum())
        lw=-.5*(xs*xs).sum(1)-logsumexp(components,axis=0)+np.log(len(mix))
        values=np.array([like.score(x) for x in xs])+lw
        np.testing.assert_allclose(logsumexp(values)-logsumexp(lw),new["dev_quadrature"][-1]["dev_independent_log_bf"][rep],atol=1e-8,rtol=0)
        i=np.argmax(values);peaks.append((xs[i],mix[i%len(mix)][1]))
    rng=np.random.default_rng([seed,350199])
    attempts=[];bounds=[]
    for mu,L in peaks:
        for scale in (.1,.25,.5):
            A=scale*L; z=rng.standard_normal((256,6));x=z@A.T+mu
            weights=.5*((z*z).sum(1)-(x*x).sum(1))+np.log(np.diag(A)).sum()
            k=int(sum(like.score(v)+w>=24. for v,w in zip(x,weights)))
            attempts.append(k)
            if k:bounds.append(float(24+np.log(beta.ppf(.001/6,k,257-k))))
    return dict(study="dev",id=tag,dev_component_counts=attempts,dev_trials_per_component=256,dev_log_threshold=24.,
                dev_family_coverage=.999,dev_log_bf_lower_bound=max(bounds,default=None))
def main():
    tasks=[]
    for f in PB.glob("dev_refined_*.json"):
        new=json.loads(f.read_text());tag=new["id"];old=json.loads((PB/f"dev_candidate_{tag}.json").read_text())
        bound=json.loads((PB/f"dev_certificate_{tag}.json").read_text())["dev_log_bf_lower_bound"]
        if new["dev_accept"] and not new["dev_decision_stable"] and bound is None:tasks.append((old,new))
    assert len(tasks)==1
    old,new=tasks[0];ring=old["dev_rings"];session=old["field_session"];tag=old["id"]
    row=next(x for x in candidates(ring) if x["id"]==tag)
    r=query_rays([row],ring)[tag];path,d=configure(session,ring);trace=Trace(path)
    with np.load(path) as archive:chart,old_pose,release=archive["camera0_from_initial_chart"],archive["map"],archive["map_release_t"]
    if row["query_session"]=="oq02":
        query=next(q for q in json.loads((OQ02/f"p2/{ring}r.queries.json").read_text()) if q["query"]==row["query"])
        cov=np.asarray(query["winner"]["cov"])
    else:cov=np.asarray(json.loads((S32/f"oq01_A1_{ring}r.graph.json").read_text())["loop_cov_right"])
    class Done(Exception):pass
    class Graph(vg.VarianceGraph):
        def __init__(self,*a):super().__init__(*a,path=trace)
        def retire(self,flush=False):
            k=self.cams[0][0] if len(self.cams)>8 else None
            super().retire(flush)
            if k!=row["old"]:return
            assert self.last_time==release[k]
            np.testing.assert_allclose(chart@self.mapped[k],old_pose[k],atol=1e-12,rtol=0)
            T=self.mapped[k]@row["T"];grid=Grid(self.field,T,r[0])
            try:out=resolve(Likelihood(grid,T,r,cov,old["dev_radial_sigma_m"]),old,new,tag)
            finally:grid.close()
            save(PB/f"dev_postfreeze_{tag}.json",out);print(out,flush=True);raise Done
    replay.EventGraphMAP=Graph
    try:replay.replay("oq01",1,ring,inputs=d)
    except Done:pass
if __name__=="__main__":main()
