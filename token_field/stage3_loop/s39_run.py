"""A3 on released lagged states. Evaluator and reference trajectories are excluded."""
import json
import sys
import numpy as np
from s39_retire import OUT
from s38_run import ROOT, RUN, S32, S36, SEAL as A2_SEAL, OUT as S38, VERIFIER, RINGS, read, d2_path, guard, save, check_manifest, invT
from s38_kernel import multi, single

SEAL=OUT/"operator3_v3_a3.sha256"
LAG_SEAL=OUT/"dev_lag_inputs.sha256"


def load_nodes(s,r):
    path=OUT/f"dev_lag_{s}_{r}r.npz"
    with np.load(path) as z:
        lag,t,ret,Z,cov=(z[k] for k in ("map","t","retired_t","Z","cov"))
    with np.load(d2_path(s,r)) as z:
        live,pub=z["live"],z["release_t"]
        for a,k in ((lag,"map"),(t,"t"),(ret,"map_release_t")):
            np.testing.assert_array_equal(a,z[k])
    assert (np.diff(t)>0).all() and (np.diff(ret)>=0).all() and (ret>=pub).all()
    np.linalg.cholesky(cov)
    np.testing.assert_allclose(np.linalg.solve(lag[:-1],lag[1:]),Z,rtol=0,atol=2e-13)
    return lag,t,ret,Z,cov,live,pub


def save_output(s,r,history,t,ret,live,pub,events,tracking,**extra):
    # Distinct input and output clocks: q may have retired several exposures after it was captured.
    stamps=np.array([item[0] for item in tracking])
    anchors=np.array([item[1] for item in tracking])
    assert np.all(np.diff(stamps)>=0)
    index=np.searchsorted(stamps,pub,side="right")-1
    valid=index>=0
    Q=np.full_like(live,np.nan)
    Q[valid]=anchors[index[valid]]
    current=Q@live
    for j,(stamp,_,q) in enumerate(tracking):
        assert stamp==ret[q]
    guard()
    name=f"dev_{s}_{r}r_A3"
    with (OUT/(name+".npz")).open("xb") as f:
        np.savez_compressed(f,t=t,map=history,live=live,retired_t=ret,live_release_t=pub,
                            map_from_odom=Q,map_pose_at_release=current,map_frame_valid=valid,
                            transform_event_t=stamps,transform_event_Q=anchors,
                            transform_query_frame=np.array([x[2] for x in tracking]),**extra)
    save(OUT/(name+"_events.json"),dict(study="dev",route=s,ring=r,arm="A3",events=events))


def event(e,ret,t,pub,nodom,nloops,info,optimized_q):
    q=e["query"]; now=ret[q]
    last=int(np.searchsorted(pub,now,side="right")-1)
    return dict(source=e["route"],old=e["old"],query=q,capture_t=t[q],a2_insertion_t=pub[q],
                insertion_t=now,available_camera_frame=last,extra_frames=last-q,extra_seconds=now-pub[q],
                odometry_edges=nodom,loop_edges=nloops,optimized_query_pose=optimized_q.tolist(),**info)


def current(r,selected,first,current):
    prior,_,prior_ret,prior_Z,prior_cov,_,_=first
    lag,t,ret,Z,cov,live,pub=current
    assert prior_ret[-1]<pub[0] and selected[0]["route"]=="oq01"
    prior=invT(prior[0])@prior
    prior[0]=np.eye(4)
    m=len(prior)
    history=[];active=[];events=[];tracking=[]
    B=None;Q=np.eye(4)
    for q,pose in enumerate(lag):
        history.append(Q@pose)
        if q not in selected:
            continue
        guard()
        e=selected[q];active.append(e)
        H=np.asarray(history)
        if B is None:
            B=H[-1]@invT(np.asarray(e["T"]))@invT(prior[e["old"]])
        assert all(x["query"]<=q and (x["old"]<x["query"] or x["route"]=="oq01") for x in active)
        src=[*range(m-1),*range(m,m+q)];dst=[*range(1,m),*range(m+1,m+q+1)]
        n=len(src)
        for x in active:
            src.append(x["old"]+(0 if x["route"]=="oq01" else m))
            dst.append(m+x["query"])
        nodes=np.concatenate([prior,invT(B)@H])
        z=np.concatenate([prior_Z,Z[:q],np.array([x["T"] for x in active])])
        v=np.concatenate([prior_cov,cov[:q],np.array([x["cov"] for x in active])])
        opt,info=multi(nodes,src,dst,np.broadcast_to(np.eye(4),(len(src),4,4)),z,v,n,True)
        prior=opt[:m]
        np.testing.assert_array_equal(prior[0],np.eye(4))
        H=B@opt[m:];history=list(H)
        Q=H[-1]@invT(pose)
        optimized=opt[-1]
        tracking.append((ret[q],optimized@invT(live[q]),q))
        events.append(event(e,ret,t,pub,n,len(active),info,optimized))
    assert len(events)==len(selected)
    save_output("oq02",r,invT(B)@np.asarray(history),t,ret,live,pub,events,tracking,
                joint_oq01_map=prior,s37_public_from_map=B)


def standalone(r,first,e):
    lag,t,ret,Z,cov,live,pub=first
    old,q=e["old"],e["query"]
    assert (old,q)==(36,300)
    canonical=invT(lag[0])@lag
    canonical[0]=np.eye(4)
    z=np.concatenate([Z[:q],np.asarray(e["T"])[None]])
    v=np.concatenate([cov[:q],np.asarray(e["cov"])[None]])
    opt,info=single(canonical[:q+1],z,v,old,True)
    np.testing.assert_array_equal(opt[0],np.eye(4))
    Q=opt[-1]@invT(canonical[q])
    mapped=np.concatenate([opt,Q@canonical[q+1:]])
    ev=event(e,ret,t,pub,q,1,info,opt[-1])
    tracking=[(ret[0],opt[0]@invT(live[0]),0),(ret[q],opt[-1]@invT(live[q]),q)]
    save_output("oq01",r,mapped,t,ret,live,pub,[ev],tracking)


def run(r):
    guard()
    for path in (SEAL,LAG_SEAL,A2_SEAL,VERIFIER,S36/"dev_verifier_predictions.sha256"):
        check_manifest(path)
    evidence={x["id"]:x for s in ("oq01","oq02") for x in read(S36/f"dev_point_{s}_{r}r.json")["scores"]}
    selected={}
    for row in read(S36/f"oq02/{r}r.queries.json"):
        e=row["winner"];k=f"{e['route']}_{e['old']}-oq02_{e['query']}-{r}r"
        assert e["accepted"]==evidence[k]["accepted"]==(evidence[k]["total_log_bf"]>0.)
        if e["accepted"]:selected[e["query"]]=e
    s=read(S36/f"oq01/{r}r.graph.json")
    assert s["accepted"] and evidence[s["id"]]["total_log_bf"]>0.
    g=read(S32/f"oq01_A1_{r}r.graph.json")
    first=load_nodes("oq01",r)
    standalone(r,first,dict(old=s["old"],query=s["query"],route="oq01",T=g["loop_pose"],cov=g["loop_cov_right"]))
    current(r,selected,first,load_nodes("oq02",r))
    print("dev A3 two routes",r,flush=True)


if __name__=="__main__":run(int(sys.argv[1]))
