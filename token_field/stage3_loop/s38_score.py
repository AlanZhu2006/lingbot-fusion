"""Dev evaluator for sealed S3-8 outputs. GT is opened only after both seals."""
import csv
import json
import numpy as np
from scipy.spatial.transform import Rotation
from s38_run import ARMS, OUT, RINGS, RUN, S32, S36, S37, SEAL, read, check_manifest, guard, save, d2_path
from token_field.oq02.evaluate import SEQ, metric, quarters, reference
from token_field.stage3_loop.s32_pgo import log6
from s36_score import edge_labels


def relative(p):
    return np.linalg.solve(p[:-1],p[1:])


def deformation(p,z):
    delta=np.linalg.solve(z,relative(p))
    values=(np.linalg.norm(delta[:,:3,3],axis=1),np.degrees(Rotation.from_matrix(delta[:,:3,:3]).magnitude()))
    out={}
    for name,v in zip(("m","deg"),values):
        out[name]=dict(max=float(max(v)),mean=float(np.mean(v)),max_over_mean=float(max(v)/np.mean(v)),
                       peak_edge=int(np.argmax(v)))
    return out


def assess(p,gt,valid):
    g=gt[valid]
    d=np.r_[0.,np.linalg.norm(np.diff(g[:,:3,3],axis=0),axis=1).cumsum()]
    out=metric(p[valid],g)
    out["quarter_rmse_m"]=quarters(p[valid],g,d)
    return out


def squared(residual,cov):
    error=log6(residual)
    return np.einsum("ij,ij->i",error,np.linalg.solve(cov,error[...,None])[...,0])


def cost_check(session,ring,events,poses,prior,Z,cov):
    """Rebuild the last graph from saved poses and archived factors in map coordinates."""
    q=events[-1]["query"]
    s_odom=squared(np.linalg.solve(Z[:q],relative(poses[:q+1])),cov[:q])
    if session=="oq02":
        np.testing.assert_array_equal(prior[0],np.eye(4))
        with np.load(S32/f"oq01_A1_{ring}r.odom.npz") as f:
            s_odom=np.r_[s_odom,squared(np.linalg.solve(f["Z"],relative(prior)),f["cov"])]
        loop_edges=[x["winner"] for x in read(S36/f"oq02/{ring}r.queries.json") if x["winner"]["accepted"]]
    else:
        m=read(S32/f"oq01_A1_{ring}r.graph.json")
        loop_edges=[dict(query=q,old=events[-1]["old"],route=session,T=m["loop_pose"],cov=m["loop_cov_right"])]
    s_loop=[]
    for e in loop_edges:
        source=poses if e["route"]==session else prior
        rel=np.linalg.solve(source[e["old"]],poses[e["query"]])
        s_loop.append(squared(np.linalg.solve(e["T"],rel),np.asarray(e["cov"])))
    total=float(np.sum(s_odom)+10.*np.log1p(np.asarray(s_loop)/4.).sum())
    assert len(s_odom)==events[-1]["odometry_edges"] and len(s_loop)==events[-1]["loop_edges"]
    reported=events[-1]["final" if session=="oq02" else "objective_final"]
    np.testing.assert_allclose(total,reported,rtol=2e-9,atol=1e-8)
    return dict(recomputed=total,solver_reported=reported,odometry_edges=len(s_odom),loops=len(s_loop))


def render(data,verdict):
    lines=["# S3-8 dev correction study","",(OUT/"dev_preregistration.md").read_text().strip(),"",
           f"**Dev {'PASS' if verdict['passes'] else 'FAIL'}.** A2 OQ02 ATE meets D2 in {len(verdict['ate_cases'])}/4 LiDAR settings. "
           f"The translation RPE10 limit holds in {len(verdict['rpe_cases'])}/4. False accepted edges on OQ02: {verdict['false_edges_oq02']}.","",
           "Every measurement is dev. Map ATE and quarter RMSE use one whole-route rigid alignment. RPE10 uses every valid 10 m pair. Edge deformation is max/mean over the route’s D2 odometry edges, separately for translation and rotation. T/F counts are accepted edge instances. The D2 lagged-map row reports its difference from the same published D2 odometry edges.","",
           "| Route | Rings | Map | T/F | ATE m | RPE10 m / ° | Δ RPE10 m vs D2 | Quarter RMSE m | Edge max/mean m / ° |",
           "|---|---:|---|---:|---:|---|---:|---|---|"]
    for s in ("oq02","oq01"):
        for r in RINGS:
            d=data[s][str(r)]
            for a in ("D2",*ARMS):
                m=d["arms"][a]
                cnt=m["accepted"]; edge=m["deformation"]
                q=" / ".join(f"{v:.3f}" for v in m["quarter_rmse_m"])
                lines.append(f"| {s} | {r} | {a} | {cnt['true']}/{cnt['false']} | {m['rigid_ate_m']:.4f} | {m['rpe10']['m']:.4f} / {m['rpe10']['deg']:.3f} | {m['delta_rpe10_m_pct']:+.2f}% | {q} | {edge['m']['max_over_mean']:.2f} / {edge['deg']['max_over_mean']:.2f} |")
    lines.extend(["","## Live odometry (shared by all arms)","",
                  "| Route | Rings | Live ATE m | Live RPE10 m / ° | Pairs | Live quarter RMSE m |","|---|---:|---:|---|---:|---|"])
    for s in ("oq02","oq01"):
        for r in RINGS:
            m=data[s][str(r)]["live"];q=" / ".join(f"{v:.3f}" for v in m["quarter_rmse_m"])
            lines.append(f"| {s} | {r} | {m['rigid_ate_m']:.4f} | {m['rpe10']['m']:.4f} / {m['rpe10']['deg']:.3f} | {m['rpe10']['n']} | {q} |")
    lines.extend(["","A0 recovered S3-6 correction and A1 recovered S3-7 joint-free correction exactly in the archived chart. The A1/A2 OQ02 artifacts express the map in the fixed OQ01 gauge and record the constant chart conversion. Standalone OQ01 uses one graph, so A0 and A1 coincide. Each pose archive contains the D2 live trajectory, the piecewise-constant map-from-odometry transform, the map pose at the time of release and the final retrospective map. Each A2 final objective was independently reconstructed from its odometry and loop factors.",""])
    with (OUT/"dev_report.md").open("x") as f:f.write("\n".join(lines))


def main():
    guard()
    for p in (SEAL,OUT/"dev_predictions.sha256"):
        check_manifest(p)
    sessions=("oq01","oq02")
    t={};gt={};valid={}
    for s in sessions:
        with np.load(d2_path(s,64)) as f:t[s]=f["t"]
        ref=RUN/"long-oxford/raw/gt-tum.txt" if s=="oq01" else SEQ/"processed/trajectory/gt-tum.txt"
        gt[s],valid[s]=reference(ref,t[s])
    data={s:{} for s in sessions}
    control=read(S36/"dev_results.json")["routes"]
    comparisons=[]
    for r in RINGS:
        decision=edge_labels(r,gt,valid)
        for s in sessions:
            selection=[e for e in decision if e["query_session"]==s and e["accepted"]]
            counts=dict(true=sum(e["true"] for e in selection),false=sum(not e["true"] for e in selection),
                        within=sum(e["source"]==s for e in selection),cross=sum(e["source"]!=s for e in selection))
            with np.load(d2_path(s,r)) as f:
                raw,base=f["live"],f["map"];np.testing.assert_array_equal(t[s],f["t"])
                if s=="oq02":Z,cov=f["odom_Z"],f["odom_cov"]
            if s=="oq01":
                with np.load(S32/f"oq01_A1_{r}r.odom.npz") as f:Z,cov=f["Z"],f["cov"]
            entry=dict(live=assess(raw,gt[s],valid[s]),arms={})
            for a in ("D2",*ARMS):
                if a=="D2":
                    p=base
                else:
                    with np.load(OUT/f"dev_{s}_{r}r_{a}.npz") as f:
                        np.testing.assert_array_equal(f["live"],raw)
                        np.testing.assert_array_equal(f["t"],t[s])
                        np.testing.assert_allclose(f["map_from_odom"]@raw,f["map_pose_at_release"],rtol=0,atol=1e-11)
                        p=f["map"]
                        prior=f["joint_oq01_map"] if "joint_oq01_map" in f else None
                    ev=read(OUT/f"dev_{s}_{r}r_{a}_events.json")["events"]
                    assert [(e["source"],e["old"],e["query"]) for e in ev]==[(e["source"],e["old"],e["query"]) for e in selection]
                m=assess(p,gt[s],valid[s]);m["deformation"]=deformation(p,Z)
                m["accepted"]=counts if a!="D2" else dict.fromkeys(counts,0)
                if a=="A2":m["objective_check"]=cost_check(s,r,ev,p,prior,Z,cov)
                if a in ("D2","A0"):
                    old=control[s][str(r)]["d2" if a=="D2" else "corrected"]
                    for got,want in ((m["rigid_ate_m"],old["rigid_ate_m"]),(m["rpe10"]["m"],old["rpe10"]["m"]),(m["rpe10"]["deg"],old["rpe10"]["deg"]),(m["quarter_rmse_m"],old["quarter_rmse_m"])):
                        np.testing.assert_allclose(got,want,rtol=1e-10,atol=1e-11)
                entry["arms"][a]=m
                d=entry["arms"]["D2"]
                m["delta_ate_m"]=m["rigid_ate_m"]-d["rigid_ate_m"]
                m["delta_rpe10_m_pct"]=100*(m["rpe10"]["m"]/d["rpe10"]["m"]-1)
                m["delta_rpe10_deg_pct"]=100*(m["rpe10"]["deg"]/d["rpe10"]["deg"]-1)
                comparisons.append(dict(study="dev",route=s,ring=r,arm=a,ate_m=m["rigid_ate_m"],
                    delta_ate_m=m["delta_ate_m"],rpe10_m=m["rpe10"]["m"],rpe10_deg=m["rpe10"]["deg"],rpe10_pairs=m["rpe10"]["n"],
                    delta_rpe10_m_pct=m["delta_rpe10_m_pct"],delta_rpe10_deg_pct=m["delta_rpe10_deg_pct"],
                    **{f"q{i}_rmse_m":v for i,v in enumerate(m["quarter_rmse_m"],1)},
                    **{f"accepted_{k}":v for k,v in m["accepted"].items()},
                    edge_max_over_mean_m=m["deformation"]["m"]["max_over_mean"],edge_max_over_mean_deg=m["deformation"]["deg"]["max_over_mean"],
                    live_ate_m=entry["live"]["rigid_ate_m"],live_rpe10_m=entry["live"]["rpe10"]["m"],live_rpe10_deg=entry["live"]["rpe10"]["deg"]))
            data[s][str(r)]=entry
    ate=[];rpe=[];false=0
    for r in RINGS:
        arms=data["oq02"][str(r)]["arms"];a,d=arms["A2"],arms["D2"]
        if a["rigid_ate_m"]<=d["rigid_ate_m"]:ate.append(r)
        if a["rpe10"]["m"]<=1.10*d["rpe10"]["m"]:rpe.append(r)
        false+=a["accepted"]["false"]
    verdict=dict(passes=len(ate)>=3 and len(rpe)==4 and false==0,ate_cases=ate,rpe_cases=rpe,false_edges_oq02=false)
    with (OUT/"dev_metrics.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
    save(OUT/"dev_results.json",dict(study="dev",verdict=verdict,routes=data))
    render(data,verdict)
    print("dev",verdict,flush=True)


if __name__=="__main__":main()
