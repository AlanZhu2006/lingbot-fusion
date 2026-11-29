"""S3-0 evaluator. Only this module opens truth and freezes privileged addresses."""
import argparse
from collections import Counter
import json
import numpy as np
from . import probe, score
from .s21_memory import eligible, centres
from .s22_eval import session_truth
from .s30_io import (ROOT,S22,S20,BUNDLE,OUT,ARCH,MODEL,OQ_D2,EVENTS,SENTINELS,READING,
                     sha,read,write,poses,d_path,baseline)

def valid(p):
    return np.isfinite(p).all(axis=(-1,-2))


def gauge_stats(p,g,sa):
    fit=score.fit(p,g)
    rigid=dict(fit,scale=sa)
    rigid["translation"]=(g[:,:3,3].mean(0)-sa*np.array(rigid["rotation"])@p[:,:3,3].mean(0)).tolist()
    return fit,rigid


def diagnostic(p,g,seam):
    a=valid(g[:seam]); b=valid(g[seam:])
    fa=score.fit(p[:seam][a],g[:seam][a])
    pb,gb=p[seam:][b],g[seam:][b]
    fb,rb=gauge_stats(pb,gb,fa["scale"])
    fits={k:score.segment(score.apply(pb,fit),gb) for k,fit in
          [("frozen_A",fa),("rigid_B_fixed_sA",rb),("full_B",fb)]}
    return dict(s_A=fa["scale"],s_B=fb["scale"],covered_A=int(sum(a)),covered_B=int(sum(b)),
                raw_B=score.segment(pb,gb),fits=fits)


def source_audit(event,a,b,g,seam):
    rows=[json.loads(s) for s in (S22/f"{event}_retrieval.jsonl").read_text().splitlines()][seam:]
    assert all(row["session"]==b and row["session_index"]==j for j,row in enumerate(rows))
    out={}
    for kind in ("R","O"):
        groups={}
        for name,subset in [("all",rows),("GT_covered",[r for r,v in zip(rows,valid(g[seam:])) if v])]:
            labels={(): "missing",(a,): "pure_A",(b,): "pure_B",(a,b): "seam"}
            groups[name]=dict(Counter(labels[tuple(r[kind]["source_sessions"])] for r in subset))
        out[kind]=groups
    return out


def near(ids,truth,q):
    # Rectified positive camera z is the optical axis.
    old=truth[ids]
    return bool(np.any((np.linalg.norm(old[:,:3,3]-q[:3,3],axis=1)<=1.) &
                       ((old[:,:3,2]@q[:3,2])>=np.cos(np.pi/4))))


def record(event,scope,selector,old_session,b_session,t,refs,control=False,count=None,first=None,wrong=None):
    return dict(id=f"{event}_{scope}_{selector}_{t}",event=event,scope=scope,selector=selector,
                old_session=old_session,query_session=b_session,t=int(t),
                refs=[int(x) for x in refs] if refs is not None else None,
                control=bool(control),eligible_blocks=count,block_start=first,wrong_start=wrong)


def prepare():
    assert (OUT/"predeclared_reading.md").read_text().strip()==READING
    meta=read(BUNDLE/"fixtures/s22_inputs.json")
    truth={s:session_truth(s,meta) for s in meta}
    diag={}; audit={}; queries=[]; support={}
    files=[MODEL,ARCH,OQ_D2,BUNDLE/"configs/base-streaming.json",BUNDLE/"fixtures/s22_inputs.json",
           BUNDLE/"fixtures/oq01_input.npz",*[BUNDLE/f"{s}_rgb.tar" for s in ("hilti","Dec1","Dec2","oq01")],
           *[d_path(e) for e in EVENTS],*[S22/f"{e}_retrieval.jsonl" for e in SENTINELS],
           probe.HILTI/"camera_calibration/kalibr_imucam_chain.yaml",
           *[probe.HILTI/f"groundtruth_all/floor_6_{m['date']}_run_{m['run']}.txt" for m in meta.values()],
           ROOT/"runs/token-field-gate-m1/oq01_m1_data.tar"]
    digests={str(p):sha(p) for p in files}
    assert digests[str(MODEL)]==probe.SHA
    for e in EVENTS:
        done=read(d_path(e).with_suffix(".done.json"))
        assert digests[str(d_path(e))]==done["files"][d_path(e).name]
    for line in (BUNDLE/"SOURCE_BUNDLE.sha256").read_text().splitlines():
        digest,path=line.split(maxsplit=1)
        if str(BUNDLE/path) in digests: assert digest==digests[str(BUNDLE/path)]
    write(OUT/"input_hashes.json",digests)
    for e,(a,b) in EVENTS.items():
        if e=="OQ01": continue
        p=poses(e); ga,gb=truth[a],truth[b]; seam=len(ga)
        g=np.concatenate([ga,gb]); assert len(p)==len(g)
        diag[e]=diagnostic(p,g,seam)
        audit[e]=source_audit(e,a,b,g,seam)
        grid=list(range(10,len(gb),10))
        controls={grid[j] for j in np.rint(np.linspace(0,len(grid)-1,8)).astype(int)}
        support[e]={}
        for t in grid:
            n=min(eligible(t+seam),(seam-8)//16)
            ck=centres(p[:seam,:3,3],n); cg=centres(ga[:,:3,3],n)
            possible=near(np.arange(8,8+16*n),ga,gb[t])
            for sel,keys,q in [("R",ck,p[seam+t-1]),("O",cg,gb[t])]:
                good=np.flatnonzero(np.isfinite(keys).all(1))
                start=wrong=None; refs=None
                if len(good) and valid(q):
                    j=int(good[np.linalg.norm(keys[good]-q[:3,3],axis=1).argmin()])
                    start=8+16*j
                    refs=[start+i for i in (0,4,8,12)]
                    if sel=="R" and t in controls:
                        others=np.flatnonzero(np.arange(n)!=j)
                        wrong=8+16*int(others[np.argmax(np.linalg.norm(ck[others]-ck[j],axis=1))])
                r=record(e,"grid",sel,a,b,t,refs,t in controls and sel=="R",n,start,wrong)
                queries.append(r)
                support[e][r["id"]]=dict(query_covered=bool(valid(gb[t])),opportunity=possible,
                    selected4=refs is not None and near(refs,ga,gb[t]),
                    selected16=start is not None and near(np.arange(start,start+16),ga,gb[t]))
        old,t=SENTINELS[e]; refs=[old+i for i in (-12,-8,-4,0)]
        assert near([old],ga,gb[t]) and max(refs)<8+16*min((seam-8)//16,eligible(t+seam))
        queries.append(record(e,"sentinel","fixed",a,b,t,refs))
        queries.append(record(e,"contiguous","fixed",a,a,47,list(range(40,44))))
    e="OQ01"; p=poses(e); t=300; n=eligible(t)
    keys=centres(p[:,:3,3],n)
    j=int(np.linalg.norm(keys-p[t-1,:3,3],axis=1).argmin())
    other=np.flatnonzero(np.arange(n)!=1)
    wrong=8+16*int(other[np.argmax(np.linalg.norm(keys[other]-keys[1],axis=1))])
    queries.append(record(e,"fixed","fixed",e,e,t,[24,28,32,36],True,n,24,wrong))
    # Retain discovery as a separate, blind readout even if the chosen block differs.
    queries.append(record(e,"retrieval","R",e,e,t,[8+16*j+k for k in (0,4,8,12)],False,n,8+16*j))
    queries.append(record(e,"contiguous","fixed",e,e,47,list(range(40,44))))
    assert sum(q["scope"]=="grid" and q["selector"]=="R" for q in queries)==150
    assert sum(v["query_covered"] for d in support.values() for k,v in d.items() if "_R_" in k)==149
    assert sum(v["selected4"] for k,v in support["E4"].items() if "_O_" in k)==0
    write(OUT/"diagnosis_cpu.json",dict(continuous=diag,legacy_source_audit=audit,
        grid_support=support,oq_blind_start=8+16*j,oq_blind_hit=j==1))
    write(OUT/"queries.json",queries)
    print("CPU diagnosis and queries frozen",len(queries),flush=True)


def freeze_scales():
    # This step reads no tested displacement. Each scale uses only A records.
    from .s30_io import OQ_D2
    qlist={r["id"]:r for r in read(OUT/"queries.json")}
    plan=read(OUT/"schedule.json")
    d={e:poses(e) for e in EVENTS}
    diagnosis=read(OUT/"diagnosis_cpu.json")["continuous"]
    meta=read(BUNDLE/"fixtures/s22_inputs.json")
    july_path=ROOT/"runs/stage1-diag-20261128/D2/hilti_f6_run1_A8_0r.npz"
    with np.load(july_path) as f: times=f["t"]; xyz=f["live"][:,:3,3]
    with np.load(OQ_D2) as f: oq_scale=np.exp(f["live_eta"]); oq_ids=f["cam0_id"]
    with np.load(BUNDLE/"fixtures/oq01_input.npz") as f: np.testing.assert_array_equal(oq_ids,f["ids"])
    with np.load(ARCH) as f: oq=f["poses_c2w"].astype(float)
    records={}
    for row in plan["rows"]:
        q=qlist[row["id"]]; ids=row["refs"]; e=q["event"]; a=q["old_session"]
        k=e+":"+a+":"+",".join(map(str,ids))
        if k in records: continue
        source="GT-A Sim(3) scale times stored D old RMS (privileged)"
        if a=="OQ01":
            bm=baseline(oq[ids])*oq_scale[ids[-1]]
            source="archived A8 old pose RMS times D2 causal scale at anchor"
        elif a=="Jul":
            stamps=np.array(meta[a]["stamps_ns"])[ids]*1e-9
            assert min(stamps)>=times[0] and max(stamps)<=times[-1]
            old=np.repeat(np.eye(4)[None],4,axis=0)
            old[:,:3,3]=np.stack([np.interp(stamps,times,xyz[:,i]) for i in range(3)],axis=1)
            bm=baseline(old)
            source="July D2 live camera centres interpolated at four old exposure times"
        else:
            bm=baseline(d[e][ids])*diagnosis[e]["s_A"]
        records[k]=dict(old_rms_m=float(bm),source=source)
    write(OUT/"old_metric_records.json",records)
    write(OUT/"metric_input_provenance.json",{str(july_path):sha(july_path)})


def load_truth():
    meta=read(BUNDLE/"fixtures/s22_inputs.json")
    truth={s:session_truth(s,meta) for s in meta}
    ids=np.load(BUNDLE/"fixtures/oq01_input.npz")["ids"]
    truth["OQ01"]=score.oq_truth(ids)
    return truth


METRICS=("rotation_deg","direction_deg","normalized","translation_m")


def error_row(q,p,truth):
    from token_field.stage0_lingbot_v2.math_utils import so3_angle_deg
    g=truth[q["query_session"]][q["t"]]; refs=p["refs"]
    ref=truth[q["old_session"]][refs] if refs else None
    anchor_ok=ref is not None and bool(valid(ref[-1]))
    ends=bool(valid(g)) and anchor_ok
    gold_b=baseline(ref) if ref is not None and valid(ref).all() else None
    bh=p["predicted_old_rms"]; scale=p["metres_per_unit"]
    out=dict(id=q["id"],event=q["event"],scope=q["scope"],selector=q["selector"],arm=p["arm"],
             refs=refs,query_covered=bool(valid(g)),anchor_covered=anchor_ok,ends=ends,
             truth_old_rms=gold_b,old_GT_complete=gold_b is not None,
             degenerate_predicted_baseline=bh==0,degenerate_truth_baseline=gold_b==0,
             undefined_direction=False,metric_eligible=ends,success=False,failure=p["failure"],
             **dict.fromkeys(METRICS))
    if not ends or p["T"] is None: return out
    z=np.linalg.inv(ref[-1])@g; pred=np.asarray(p["T"])
    gt_t=z[:3,3]; t=pred[:3,3]
    out["rotation_deg"]=float(so3_angle_deg(z[:3,:3].T@pred[:3,:3]))
    n1,n2=np.linalg.norm(gt_t),np.linalg.norm(t)
    if n1>0 and n2>0:
        out["direction_deg"]=float(np.degrees(np.arctan2(np.linalg.norm(np.cross(gt_t,t)),gt_t@t)))
    else: out["undefined_direction"]=True
    if gold_b is not None and gold_b>0 and bh is not None and bh>0:
        out["normalized"]=float(np.linalg.norm(t/bh-gt_t/gold_b))
    if scale is not None:
        out["translation_m"]=float(np.linalg.norm(scale*t-gt_t))
        out["success"]=bool(out["translation_m"]<=.5 and out["rotation_deg"]<=5.)
    return out


def percentiles(x):
    return [float(n) for n in np.percentile(x,[50,90])] if len(x) else [None,None]


def summarize(rows,base):
    out=dict(attempts=len(rows),covered_query=sum(r["query_covered"] for r in rows),
             covered_endpoints=sum(r["ends"] for r in rows),
             covered_old4=sum(r["query_covered"] and r["old_GT_complete"] for r in rows),
             failures=dict(Counter(r["failure"] for r in rows if r["failure"])),
             covered_failures=sum(bool(r["failure"]) and r["ends"] for r in rows),
             success=sum(r["success"] for r in rows),metric_denominator=sum(r["metric_eligible"] for r in rows),
             degenerate_predicted=sum(r["degenerate_predicted_baseline"] for r in rows),
             degenerate_truth=sum(r["degenerate_truth_baseline"] for r in rows),
             undefined_directions=sum(r["undefined_direction"] for r in rows))
    out["paired"]={}
    for k in METRICS:
        pairs=[(r[k],base[r["id"]][k]) for r in rows if r[k] is not None and base[r["id"]][k] is not None]
        a=np.array([x for x,_ in pairs]); d=np.array([y for _,y in pairs])
        ap=percentiles(a); dp=percentiles(d)
        out["paired"][k]=dict(n=len(pairs),arm=ap,D=dp,
            delta_quantiles=[x-y for x,y in zip(ap,dp)] if pairs else [None,None],
            paired_difference=percentiles(a-d))
    return out


def evaluate():
    qlist=read(OUT/"queries.json"); query={q["id"]:q for q in qlist}
    truth=load_truth(); predictions=read(OUT/"predictions.json")
    read_metrics=read(OUT/"old_metric_records.json")
    metrics=[error_row(query[p["id"]],p,truth) for p in predictions]
    # An extra scoring convention for the existing wrong-history predictions:
    # assign their output to the originally claimed anchor. No new inference.
    for p in predictions:
        if p["arm"]!="wrong": continue
        q=query[p["id"]]; bm=read_metrics[q["event"]+":"+q["old_session"]+":"+",".join(map(str,q["refs"]))]["old_rms_m"]
        metrics.append(error_row(q,dict(p,refs=q["refs"],arm="wrong_claimed",
                                         metres_per_unit=bm/p["predicted_old_rms"]),truth))
    cpu=read(OUT/"diagnosis_cpu.json")
    groups={}
    lookup={(r["id"],r["arm"]):r for r in metrics}
    for r in metrics:
        key="/".join([r[k] for k in ("event","scope","selector","arm")])
        groups.setdefault(key,[]).append(r)
        if r["scope"]=="grid" and query[r["id"]]["control"] and r["arm"] in ("joint","D","PnP"):
            key="/".join([r["event"],"control","R",r["arm"]]); groups.setdefault(key,[]).append(r)
    tables={}
    for name,rows in groups.items():
        basearm="D_wrong" if rows[0]["arm"] in ("wrong","D_wrong","PnP_wrong") else "D"
        tables[name]=summarize(rows,{r["id"]:lookup[(r["id"],basearm)] for r in rows})
    images=read(OUT/"image_support.json"); cov={}
    for e,(a,b) in EVENTS.items():
        if e=="OQ01": continue
        all_b=np.flatnonzero(valid(truth[b])); ga=truth[a]; gb=truth[b]
        all_eligible=sum(near(np.arange(8,8+16*min(eligible(len(ga)+t),(len(ga)-8)//16)),ga,gb[t]) for t in all_b)
        counts={}
        for sel in ("R","O"):
            rows=[q for q in qlist if q["event"]==e and q["scope"]=="grid" and q["selector"]==sel]
            sup=[cpu["grid_support"][e][q["id"]] for q in rows]
            addressed=[q for q in rows if q["refs"]]
            matches=[images[q["id"]] for q in addressed]
            counts[sel]=dict(grid=len(rows),query_GT=sum(z["query_covered"] for z in sup),
                addressed=len(addressed),pure_A=len(addressed),eligible_opportunity=sum(z["opportunity"] for z in sup),
                coface4=sum(z["selected4"] for z in sup),coface16=sum(z["selected16"] for z in sup),
                any4_match=sum(max(v)>0 for v in matches),anchor_match=sum(v[-1]>0 for v in matches))
        sentinel=next(q for q in qlist if q["scope"]=="sentinel" and q["event"]==e)
        cov[e]=dict(all_B=len(gb),covered_B=len(all_b),covered_B_any_eligible_cofacing=int(all_eligible),
                    grid=counts,sentinel=dict(anchor=sentinel["refs"][-1],query=sentinel["t"],
                    coface_anchor=near([sentinel["refs"][-1]],ga,gb[sentinel["t"]]),
                    matches=images[sentinel["id"]]))
    controls={}
    for e in EVENTS:
        rows=[q for q in qlist if q["event"]==e and q["control"]]
        controls[e]={}
        for arm in ("swap","native","wrong","wrong_claimed"):
            result={}
            for k in METRICS:
                pairs=[(lookup[(q["id"],arm)][k],lookup[(q["id"],"joint")][k]) for q in rows]
                xx=np.array([(x,y) for x,y in pairs if x is not None and y is not None]).reshape(-1,2)
                result[k]=dict(n=len(xx),control=percentiles(xx[:,0]),joint=percentiles(xx[:,1]),
                               paired_control_minus_joint=percentiles(xx[:,0]-xx[:,1]))
            controls[e][arm]=result
    tally={}
    for sel in ("R","O"):
        tally[sel]={}
        for e in EVENTS:
            tag=f"{e}/grid/{sel}/joint" if e!="OQ01" else "OQ01/fixed/fixed/joint"
            paired=tables[tag]["paired"]
            reductions={k:100*(1-v["arm"][0]/v["D"][0]) for k,v in paired.items() if v["n"] and v["D"][0]>0}
            tally[sel][e]=dict(reductions_pct=reductions,
                half_rot_norm=all(reductions.get(k,0)>=50 for k in ("rotation_deg","normalized")),
                half_rot_m=all(reductions.get(k,0)>=50 for k in ("rotation_deg","translation_m")))
    write(OUT/"scores.json",metrics)
    return dict(reading=READING,diagnosis=cpu["continuous"],logged_source_audit=cpu["legacy_source_audit"],
                coverage=cov,oq_blind_block_start=cpu["oq_blind_start"],oq_blind_hit=cpu["oq_blind_hit"],
                tables=tables,controls=controls,descriptive_tally=tally)


def cold_diagnosis():
    truth=load_truth()
    cpu=read(OUT/"diagnosis_cpu.json"); cold={}
    for e,(a,b) in EVENTS.items():
        if e=="OQ01": continue
        gt=truth[b]; ok=valid(gt)
        travel=np.r_[0,np.linalg.norm(np.diff(gt[ok,:3,3],axis=0),axis=1).cumsum()]
        ends=np.searchsorted(travel,travel+10.); starts=np.flatnonzero(ends<len(travel)); idx=np.flatnonzero(ok)
        assert len(starts)==cpu["continuous"][e]["raw_B"]["pairs"]
        item=dict(session=b,frames=len(gt),scale=None,raw_rotation_deg=None,sim3=None,
                  rpe_pairs_local_B=list(map(list,zip(idx[starts].tolist(),idx[ends[starts]].tolist()))))
        path=OUT/f"cold_{b}.npy"
        if path.exists():
            c=np.load(path).astype(float); origin="fresh local cold stream"
        elif b in ("Jul","Dec1"):
            # These are the first sessions of independently reset D streams. No
            # subsequent frame can alter the stored causal prefix.
            source={"Jul":"E2","Dec1":"E3"}[b]
            assert EVENTS[source][0]==b
            c=poses(source)[:len(gt)]
            origin=f"archived independent cold prefix of {source}_D, identical RGB"
        else:
            cold[e]=dict(item,origin="unavailable")
            continue
        assert len(c)==len(gt)
        cg=score.fit(c[ok],gt[ok])
        raw=score.segment(c[ok],gt[ok]); sim=score.segment(score.apply(c[ok],cg),gt[ok])
        assert raw["pairs"]==len(starts)
        cold[e]=dict(item,origin=origin,scale=cg["scale"],raw_rotation_deg=raw["rpe10_deg"],sim3=sim)
    return cold

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("phase", choices=("prepare","freeze-scales","score"))
    args=ap.parse_args()
    if args.phase=="prepare":
        prepare()
    elif args.phase=="freeze-scales":
        freeze_scales()
    else:
        write(OUT/"score_tables.json",evaluate())
