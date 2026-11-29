"""Evaluate A3 only after sealing its trajectories and retirement events."""
import csv
import numpy as np
from s39_run import OUT, S38, SEAL, LAG_SEAL, RUN, S36, S32, RINGS, d2_path, read, save, guard, check_manifest
from s38_score import assess, deformation, relative, SEQ, reference, edge_labels, log6
from s39_report import report

ARMS=("D2","A0","A1","A2","A3")
SESSIONS=("oq02","oq01")


def mahalanobis(poses,measurement,covariance):
    xi=log6(np.linalg.solve(measurement,poses))
    white=np.linalg.solve(np.linalg.cholesky(covariance),xi[...,None])[...,0]
    return (white**2).sum(axis=-1)


def check_cost(s,r,p,prior,ev,Z,cov):
    last=ev[-1]
    q=last["query"]
    odom=mahalanobis(relative(p[:q+1]),Z[:q],cov[:q])
    if s=="oq02":
        with np.load(OUT/f"dev_lag_oq01_{r}r.npz") as z:
            odom=np.r_[odom,mahalanobis(relative(prior),z["Z"],z["cov"])]
        edges=[x["winner"] for x in read(S36/f"oq02/{r}r.queries.json") if x["winner"]["accepted"]]
        np.testing.assert_array_equal(prior[0],np.eye(4))
    else:
        g=read(S32/f"oq01_A1_{r}r.graph.json")
        edges=[dict(T=g["loop_pose"],cov=g["loop_cov_right"],old=last["old"],query=q,route=s)]
        np.testing.assert_array_equal(p[0],np.eye(4))
    loops=[]
    for e in edges:
        old=(p if e["route"]==s else prior)[e["old"]]
        loops.append(mahalanobis(np.linalg.solve(old,p[e["query"]]),e["T"],e["cov"]))
    total=float(odom.sum()+10*np.log1p(np.array(loops)/4).sum())
    reported=last["final" if s=="oq02" else "objective_final"]
    np.testing.assert_allclose(total,reported,rtol=2e-9,atol=1e-8)
    assert len(odom)==last["odometry_edges"] and len(loops)==last["loop_edges"]
    return dict(recomputed=total,solver_reported=reported)


def validate_events(f,ev,selection,s,raw,t,pub,ret,prior_n):
    for name,actual in (("t",t),("live",raw),("retired_t",ret),("live_release_t",pub)):
        np.testing.assert_array_equal(f[name],actual)
    assert [(e["source"],e["old"],e["query"]) for e in ev]==[(e["source"],e["old"],e["query"]) for e in selection]
    qs=[e["query"] for e in ev]
    ids=([0] if s=="oq01" else [])+qs
    times=f["transform_event_t"]; Q=f["transform_event_Q"]
    np.testing.assert_array_equal(f["transform_query_frame"],ids)
    np.testing.assert_array_equal(times,ret[ids])
    applied=np.searchsorted(times,pub,side="right")-1
    valid=applied>=0
    np.testing.assert_array_equal(f["map_frame_valid"],valid)
    assert np.isnan(f["map_from_odom"][~valid]).all()
    np.testing.assert_array_equal(f["map_from_odom"][valid],Q[applied[valid]])
    np.testing.assert_allclose(f["map_pose_at_release"][valid],Q[applied[valid]]@raw[valid],rtol=0,atol=1e-11)
    for i,e in enumerate(ev):
        q=e["query"]
        assert e["insertion_t"]==ret[q] and e["a2_insertion_t"]==pub[q] and e["capture_t"]==t[q]
        assert e["extra_seconds"]==ret[q]-pub[q] and e["extra_frames"]==int(np.searchsorted(pub,ret[q],side="right")-1-q)
        assert e["odometry_edges"]==q+prior_n and e["loop_edges"]==i+1
        np.testing.assert_allclose(Q[ids.index(q)]@raw[q],e["optimized_query_pose"],rtol=0,atol=2e-11)
    return int(np.count_nonzero(~valid))


def csv_write(name,rows):
    with (OUT/name).open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    guard()
    for path in (SEAL,LAG_SEAL,OUT/"dev_predictions.sha256",S38/"dev_delivery.sha256"):
        check_manifest(path)
    data=read(S38/"dev_results.json")["routes"]
    gt={};valid={};times={}
    for s in SESSIONS:
        with np.load(d2_path(s,64)) as z:times[s]=z["t"]
        path=SEQ/"processed/trajectory/gt-tum.txt" if s=="oq02" else RUN/"long-oxford/raw/gt-tum.txt"
        gt[s],valid[s]=reference(path,times[s])
    rows=[]; latency=[]
    for r in RINGS:
        decisions=edge_labels(r,gt,valid)
        for s in SESSIONS:
            prefix=f"dev_{s}_{r}r"
            entry=data[s][str(r)];arms=entry["arms"];d=arms["D2"]
            with np.load(OUT/f"dev_lag_{s}_{r}r.npz") as z:
                Z,cov=z["Z"],z["cov"]
            with np.load(d2_path(s,r)) as z:
                base,raw,t,ret,pub=(z[k] for k in ("map","live","t","map_release_t","release_t"))
                if s=="oq02": liveZ=z["odom_Z"]
            if s=="oq01":
                with np.load(S32/f"oq01_A1_{r}r.odom.npz") as z:liveZ=z["Z"]
            np.testing.assert_array_equal(times[s],t)
            selection=[e for e in decisions if e["query_session"]==s and e["accepted"]]
            counts=dict(true=sum(e["true"] for e in selection),false=sum(not e["true"] for e in selection),
                        within=sum(e["source"]==s for e in selection),cross=sum(e["source"]!=s for e in selection))
            assert counts==arms["A2"]["accepted"]
            ev=read(OUT/f"{prefix}_A3_events.json")["events"]
            with np.load(OUT/f"{prefix}_A3.npz") as f:
                p=f["map"];prior=f["joint_oq01_map"] if s=="oq02" else None
                warm=validate_events(f,ev,selection,s,raw,t,pub,ret,len(prior)-1 if prior is not None else 0)
            m=assess(p,gt[s],valid[s])
            m.update(accepted=counts,deformation=deformation(p,Z),deformation_vs_live=deformation(p,liveZ),
                     pre_gauge_live_frames=warm,objective_check=check_cost(s,r,p,prior,ev,Z,cov))
            m["delta_ate_m"]=m["rigid_ate_m"]-d["rigid_ate_m"]
            for unit in ("m","deg"):
                m[f"delta_rpe10_{unit}_pct"]=100*(m["rpe10"][unit]/d["rpe10"][unit]-1)
            for metric in ("rigid_ate_m","quarter_rmse_m"):
                np.testing.assert_allclose(assess(base,gt[s],valid[s])[metric],d[metric],rtol=0,atol=1e-12)
            np.testing.assert_allclose(assess(base,gt[s],valid[s])["rpe10"]["m"],d["rpe10"]["m"],rtol=0,atol=1e-12)
            assert m["rpe10"]["n"]==d["rpe10"]["n"]
            for e in ev:
                latency.append(dict(study="dev",route=s,ring=r,source=e["source"],old=e["old"],query=e["query"],
                                    previous_live_release_t=e["a2_insertion_t"],retirement_t=e["insertion_t"],
                                    available_camera_frame=e["available_camera_frame"],extra_frames=e["extra_frames"],extra_seconds=e["extra_seconds"]))
            m["latency"]={k:dict(min=min(e[k] for e in ev),median=float(np.median([e[k] for e in ev])),max=max(e[k] for e in ev))
                          for k in ("extra_frames","extra_seconds")}
            arms["A3"]=m
            for a in ARMS:
                x=arms[a]
                if a in ("A0","A1","A2"):
                    with np.load(S38/f"{prefix}_{a}.npz") as z:x["deformation_vs_lag"]=deformation(z["map"],Z)
                if a=="A3":x["deformation_vs_lag"]=x["deformation"]
                if a!="A3":x["deformation_vs_live"]=x["deformation"]
                row=dict(study="dev",route=s,ring=r,arm=a,ate_m=x["rigid_ate_m"],delta_ate_m=x["delta_ate_m"],
                         rpe10_m=x["rpe10"]["m"],rpe10_deg=x["rpe10"]["deg"],rpe10_pairs=x["rpe10"]["n"],
                         delta_rpe10_m_pct=x["delta_rpe10_m_pct"],delta_rpe10_deg_pct=x["delta_rpe10_deg_pct"],
                         **{f"q{i}_rmse_m":v for i,v in enumerate(x["quarter_rmse_m"],1)},
                         **{f"accepted_{k}":v for k,v in x["accepted"].items()},
                         live_ate_m=entry["live"]["rigid_ate_m"],live_rpe10_m=entry["live"]["rpe10"]["m"],live_rpe10_deg=entry["live"]["rpe10"]["deg"])
                for ref in ("live","lag"):
                    for unit in ("m","deg"):
                        row[f"edge_max_over_mean_vs_{ref}_{unit}"]=x[f"deformation_vs_{ref}"][unit]["max_over_mean"] if ref=="live" or a!="D2" else None
                rows.append(row)
    ate=[r for r in RINGS if data["oq02"][str(r)]["arms"]["A3"]["delta_ate_m"]<=0]
    rpe=[r for r in RINGS if data["oq02"][str(r)]["arms"]["A3"]["rpe10"]["m"]<=1.10*data["oq02"][str(r)]["arms"]["D2"]["rpe10"]["m"]]
    false=sum(data["oq02"][str(r)]["arms"]["A3"]["accepted"]["false"] for r in RINGS)
    verdict=dict(passes=len(ate)>=3 and len(rpe)==4 and false==0,ate_cases=ate,rpe_cases=rpe,false_edges_oq02=false)
    csv_write("dev_metrics.csv",rows);csv_write("dev_loop_latency.csv",latency)
    save(OUT/"dev_results.json",dict(study="dev",verdict=verdict,routes=data))
    report(data,verdict)
    print("dev",verdict,flush=True)


if __name__=="__main__": main()
