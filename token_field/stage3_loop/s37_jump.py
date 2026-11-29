"""Event-aligned dev RPE, re-anchor displacement, and odometry edge deformation."""
import csv
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr
from s37_graph import OUT, S36, RUN, S32, guard, save, invT, rel_edges, d2_path
from token_field.oq02.evaluate import metric, reference, SEQ
from token_field.stage3_loop.s32_pgo import log6


def csv_write(name, rows):
    guard()
    if not rows:
        return
    with (OUT/name).open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def magnitudes(d):
    return np.linalg.norm(d[...,:3,3],axis=-1), np.rad2deg(Rotation.from_matrix(d[...,:3,:3]).magnitude())


def pairs(gt, valid, events, models):
    good = np.flatnonzero(valid)
    G = gt[valid]
    distance = np.r_[0.,np.linalg.norm(np.diff(G[:,:3,3],axis=0),axis=1).cumsum()]
    j = np.searchsorted(distance,distance+10.)
    ix = np.flatnonzero(j<len(G))
    i,j = good[ix],good[j[ix]]
    crossed = np.searchsorted(events,j,side="right")-np.searchsorted(events,i,side="right")
    ref = invT(gt[i]) @ gt[j]
    fields = dict(first=i,last=j,n_events=crossed)
    metrics = {}
    d2live = invT(models["d2_live"][i]) @ models["d2_live"][j]
    for name, trajectory in models.items():
        rel = invT(trajectory[i]) @ trajectory[j]
        errors = magnitudes(invT(ref) @ rel)
        fields[name+"_m"],fields[name+"_deg"] = errors
        if name=="s36_live":
            np.testing.assert_allclose(rel[crossed==0],d2live[crossed==0],rtol=0,atol=2e-10)
        metrics[name] = {}
        for label,mask in (("all",np.ones(len(i),bool)),("no_cross",crossed==0),("cross",crossed>0)):
            count=int(np.sum(mask))
            metrics[name][label]=dict(n=count,**{u:float(np.sqrt(np.mean(v[mask]**2))) if count else None
                                                  for u,v in zip(("m","deg"),errors)})
        saved=metric(trajectory[valid],G)["rpe10"]
        for unit in ("m","deg"):
            np.testing.assert_allclose(metrics[name]["all"][unit],saved[unit],rtol=1e-9,atol=1e-10)
    return metrics,fields


def nearest(indices,endpoints):
    if not endpoints:
        return np.full(len(indices),-1,int)
    p=np.array(endpoints)
    return np.minimum(abs(indices[:,None]-p),abs(indices[:,None]+1-p)).min(1)


def rho(a,b):
    if len(a)<3 or np.ptp(a)<1e-10 or np.ptp(b)<1e-14:
        return None
    return float(spearmanr(a,b).statistic)


def cov_stats(cov):
    eig={}
    for name,block in (("full",cov),("rot",cov[:,:3,:3]),("trans",cov[:,3:,3:])):
        w=np.linalg.eigvalsh(block)
        assert (w[:,0]>0).all()
        eig.update({name+"_eig_min":w[:,0],name+"_eig_max":w[:,-1],name+"_spread":w[:,-1]/w[:,0]})
    return eig


def shape(v,dist):
    mean,maxval=float(v.mean()),float(v.max())
    k=int(np.argmax(v)); located=(dist>=0).any()
    nonzero=maxval>1e-10
    return dict(mean=mean,median=float(np.median(v)),p90=float(np.quantile(v,.9)),p99=float(np.quantile(v,.99)),
                max=maxval,max_over_mean=maxval/mean if nonzero else None,peak_edge=k if nonzero else None,
                peak_distance_frames=int(dist[k]) if nonzero and located else None,
                near_edge_fraction=float(np.mean(dist<=5)) if located else None,
                near_deformation_share=float(v[dist<=5].sum()/v.sum()) if nonzero and located else None)


def chain(reference_edges, mapped_edges, dist, eig):
    diff=invT(reference_edges) @ mapped_edges
    trans,rot=magnitudes(diff)
    summary={}
    for unit,v,block in (("m",trans,"trans"),("deg",rot,"rot")):
        row=shape(v,dist)
        row.update(rho_full_spread=rho(v,eig["full_spread"]),rho_block_spread=rho(v,eig[block+"_spread"]),
                   rho_block_eig_max=rho(v,eig[block+"_eig_max"]))
        summary[unit]=row
    return trans,rot,summary


def table_rows(fields,**constant):
    keys=list(fields)
    return [dict(**constant,**dict(zip(keys,values))) for values in zip(*(fields[k] for k in keys),strict=True)]


def run(s,r):
    with np.load(d2_path(s,r)) as z:
        t,live,base=z["t"],z["live"],z["map"]
        if s=="oq02":
            Z,cov=z["odom_Z"],z["odom_cov"]
        else:
            chart=z["camera0_from_initial_chart"]
    with np.load(S36/f"{s}/{r}r.npz") as z:
        new_live,new_map=z["live"],z["map"]
        np.testing.assert_array_equal(t,z["t"])
    if s=="oq02":
        record=json.loads((OUT/f"dev_as_is_{r}r_events.json").read_text())["events"]
        with np.load(OUT/f"dev_oq02_{r}r_event_edges.npz") as z:
            before,after,queries=z["before"],z["after"],z["query"].tolist()
    else:
        with np.load(S32/f"oq01_A1_{r}r.odom.npz") as z:
            Z,cov=z["Z"],z["cov"]
        rec=json.loads((S36/f"oq01/{r}r.graph.json").read_text())
        record=[];queries=[];before=after=np.empty((0,4,4))
        if rec["accepted"]:
            queries=[rec["query"]]
            record=[dict(query=rec["query"],old=rec["old"],source=s,anchor=chart@rec["anchor"]@invT(chart))]
            with np.load(S32/f"oq01_A1_{r}r.boundary.npz") as z:
                before=rel_edges(z["native_history"]);after=rel_edges(z["optimized_history"])
    assert queries==[v["query"] for v in record]
    assert len(before)==len(after)==sum(queries)
    np.testing.assert_allclose(Z,rel_edges(live),rtol=0,atol=1e-11)
    privileged_ref=SEQ/"processed/trajectory/gt-tum.txt" if s=="oq02" else RUN/"long-oxford/raw/gt-tum.txt"
    G,valid=reference(privileged_ref,t)
    models=dict(d2_live=live,d2_map=base,s36_live=new_live,s36_map=new_map)
    pair_metrics,detail=pairs(G,valid,np.array(queries,int),models)
    pair_rows=table_rows(detail,study="dev",route=s,ring=r)
    eig=cov_stats(cov); indices=np.arange(len(Z))
    endpoints=sorted({q for e in record for q in ([e["query"],e["old"]] if e["source"]==s else [e["query"]])})
    dist=nearest(indices,endpoints)
    mapped=rel_edges(new_map)
    m,deg,odom_summary=chain(Z,mapped,dist,eig)
    bm,bd,base_summary=chain(rel_edges(base),mapped,dist,eig)
    native_err=log6(invT(Z)@mapped)
    white=np.linalg.solve(np.linalg.cholesky(cov),native_err[...,None])[...,0]
    edge_rows=table_rows(dict(edge_start=indices,edge_end=indices+1,distance_from_loop_endpoint_frames=dist,
                             odom_correction_m=m,odom_correction_deg=deg,d2_map_change_m=bm,
                             d2_map_change_deg=bd,odom_mahalanobis=np.linalg.norm(white,axis=1),**eig),
                         study="dev",route=s,ring=r)
    prev=np.eye(4); offset=0; events=[]; increments=[]
    for e in record:
        q=e["query"]; current=np.asarray(e["anchor"])
        predicted=prev@live[q]
        np.testing.assert_allclose(new_live[q],current@live[q],atol=2e-12,rtol=0)
        jump_m,jump_deg=magnitudes(invT(predicted)@new_live[q])
        observed=magnitudes(invT(new_live[q-1])@new_live[q]) if q else (None,None)
        native=magnitudes(invT(live[q-1])@live[q]) if q else (None,None)
        row=dict(study="dev",route=s,ring=r,query=q,source=e["source"],old=e["old"],
                 jump_m=float(jump_m),jump_deg=float(jump_deg),published_step_m=observed[0],published_step_deg=observed[1],
                 d2_live_step_m=native[0],d2_live_step_deg=native[1],prefix_edges=q)
        for key in ("m","deg"):
            for label in ("max_over_mean","peak_edge","peak_distance_frames","near_edge_fraction","near_deformation_share",
                          "rho_full_spread","rho_block_spread","rho_block_eig_max"):
                row[f"increment_{key}_{label}"]=None
        if q:
            ends=[q,e["old"]] if e["source"]==s else [q]
            edist=nearest(indices[:q],ends)
            v,w,sh=chain(before[offset:offset+q],after[offset:offset+q],edist,{k:a[:q] for k,a in eig.items()})
            for key in ("m","deg"):
                for label,val in sh[key].items():
                    field=f"increment_{key}_{label}"
                    if field in row:row[field]=val
            increments.extend(table_rows(dict(edge_start=indices[:q],edge_end=indices[:q]+1,m=v,deg=w,
                                              distance_to_this_loop_frames=edist),study="dev",route=s,ring=r,query=q))
        events.append(row);offset+=q;prev=current
    stretches={k:dict(median=float(np.median(a)),p90=float(np.quantile(a,.9)),min=float(a.min()),max=float(a.max()))
               for k,a in eig.items()}
    summary=dict(rpe10=pair_metrics,events=len(events),odom_deformation=odom_summary,d2_map_change=base_summary,
                 odom_covariance=stretches)
    return summary,pair_rows,edge_rows,events,increments


def main():
    allrows=[[] for _ in range(4)];stats={}
    for s in ("oq02","oq01"):
        stats[s]={}
        for r in (64,16,8,4,0):
            guard()
            summary,*rows=run(s,r)
            stats[s][r]=summary
            for dst,src in zip(allrows,rows):dst.extend(src)
    assert len(allrows[2])==128
    for file,rows in zip(("dev_rpe_pairs.csv","dev_final_map_edges.csv","dev_reanchor_events.csv",
                          "dev_event_map_edge_increments.csv"),allrows):
        csv_write(file,rows)
    save(OUT/"dev_jump_summary.json",dict(study="dev",routes=stats))
    print("dev D-jump rows",*[len(rows) for rows in allrows])


if __name__=="__main__":main()
