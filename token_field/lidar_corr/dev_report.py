"""Dev route, temporal transfer, and contiguous moving-block summaries."""
import json
import sys
import numpy as np
from scipy.linalg import eigvalsh, sqrtm
from dev_common import PA, save
from dev_stats import PAIRS

def components(arr,index):
    n,s,e=arr["scalar"].T
    raw=arr["ray"]; sc=arr["score"]
    pieces=dict(scalar=np.c_[n,s,e,s*s,n*s,n*n],
                ray=np.c_[raw,raw[:,1]**2,raw[:,0]*raw[:,1],raw[:,0]**2],
                score=sc,meat=arr["meat"],outer=sc[:,:,None]*sc[:,None,:],ns=n[:,None]*sc,
                pair=arr["pair"],pose=arr["pose"],occupancy=arr["occupancy"])
    return {k:v[index] for k,v in pieces.items()}

def core(x):
    n,s,e,ss,ns,nn=x["scalar"]; mu=s/n
    den=e-s*mu; num=ss-2*mu*ns+mu*mu*nn
    rn,rs,re,rss,rns,rnn=x["ray"]; rm=rs/rn
    sm=x["score"]/n
    diag=x["meat"]-n*np.outer(sm,sm)
    joint=x["outer"]-np.outer(x["ns"],sm)-np.outer(sm,x["ns"])+nn*np.outer(sm,sm)
    eigen=eigvalsh(joint,diag)
    vals=[den/num,(re-rs*rm)/(rss-2*rm*rns+rm*rm*rnn),*np.diag(diag)/np.diag(joint),*np.sort(1/eigen)]
    for w,a,b,c in x["pair"]:
        vals.append((c-a*a/w)/(b-a*a/w) if w else 0.)
    p=x["pose"]
    if p[2]:
        vals.extend([p[0]/p[2],p[0]/den,p[1]/num,p[3]/p[4],p[5]/p[6]])
    else: vals.extend([0.]*5)
    return np.array(vals),diag,joint

names=["cell_ess_fraction","ray_ess_fraction",*["ess_"+k for k in ("rx","ry","rz","tx","ty","tz")],*[f"ess_eigen_sorted_{i+1}" for i in range(6)],*PAIRS,"pose_diag_mean","pose_trace_over_observed_energy","pose_spin_sum_over_observed_variance","pose_neighbour_cov","pose_distant_cov"]
def bootstrap(c,L=64,B=399):
    total={k:v.sum(0) for k,v in c.items()}
    estimate,diag,joint=core(total); S=len(c["scalar"])
    rng=np.random.default_rng(3501)
    lengths=[L]*(S//L)+([S%L] if S%L else [])
    starts=[rng.integers(0,S-m+1,B) for m in lengths]
    boot={}
    for k,v in c.items():
        cs=np.concatenate([np.zeros_like(v[:1]),v.cumsum(0)])
        boot[k]=sum(cs[i+m]-cs[i] for i,m in zip(starts,lengths))
    val=np.stack([core({k:v[i] for k,v in boot.items()})[0] for i in range(B)])
    lo,hi=np.quantile(val,[.025,.975],axis=0)
    stats={k:[float(a),float(l),float(h)] for k,a,l,h in zip(names,estimate,lo,hi)}
    occ=total["occupancy"]; obs=[]
    for nc,nr,s,e,t,u in occ:
        mvar=(e-s*s/nc)/nc; rvar=(u-t*t/nr)/nr
        obs.append(dict(n_cells=int(nc),mean_raw_m=s/nc,mean_variance_m2=mvar,ray_variance_m2=rvar,design_effect=mvar/rvar*nr/nc))
    return dict(spins=S,cell_rows=int(total["scalar"][0]),firings=int(total["ray"][0]),stats=stats,occupancy=obs,pair_counts=(total["pair"][:,0]/2).astype(int).tolist()),(diag,joint)
def transfer(first,last,early,late):
    def standard(pair):
        a,b=pair
        L=np.linalg.cholesky(a)
        return np.linalg.solve(L,np.linalg.solve(L,b).T).T
    train,test=map(standard,(first,last))
    def excess(model):
        d=eigvalsh(test,model)
        return float((d-np.log(d)-1).sum()/2)
    scores=[]
    for n,(a,b) in enumerate(zip(early["occupancy"][:4],late["occupancy"][:4]),1):
        base=a["ray_variance_m2"]/n
        observed=b["mean_variance_m2"]+(b["mean_raw_m"]-a["mean_raw_m"])**2
        alt=base*a["design_effect"]
        scores.append(.5*(np.log(base/alt)+observed*(1/base-1/alt)))
    return dict(late_gaussian_covariance_excess_scalar=excess(np.eye(6)*np.trace(train)/6),
                late_gaussian_covariance_excess_directional=excess(train),
                occupancy_train_to_late_logscore_gain_per_cell_by_count=scores)
def main(session):
    verified=json.loads((PA/f"dev_{session}_verification.json").read_text())
    blocks=sorted(PA.glob(f"dev_{session}_through_*.npz"))
    data={}
    for path in blocks:
        with np.load(path) as f:
            for k in f.files:data.setdefault(k,[]).append(f[k])
    data={k:np.concatenate(v) for k,v in data.items()}
    spin=data.pop("spin");assert np.array_equal(spin,np.arange(2,verified["spins"]))
    out=dict(study="dev",session=session,block_spins=64,bootstrap_draws=399,interval="estimate, 2.5th and 97.5th moving-block percentiles",results={})
    for phase in ("pre","post"):
        for budget in (1536,6144):
            tag=f"{phase}_{budget}"; a={k.removeprefix(tag+"_"):v for k,v in data.items() if k.startswith(tag+"_")}
            result={};covs={}
            for segment,idx in [("full",slice(None)),("early",slice(0,len(spin)//2)),("late",slice(len(spin)//2,None))]:
                result[segment],covs[segment]=bootstrap(components(a,idx))
            result["transfer"]=transfer(covs["early"],covs["late"],result["early"],result["late"])
            out["results"][tag]=result
    save(PA/f"dev_{session}_results.json",out)
if __name__=="__main__":main(sys.argv[1])
