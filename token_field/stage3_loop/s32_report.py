"""Paired S3-2 readout and causal/coordinate checks on all saved arrays."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from token_field.stage3_loop.report import rigid_chart,metrics,relative_error,table,read,RINGS
from token_field.stage3_loop.integrity import D2,ROOT,digest,OUT as S31
from token_field.stage3_loop.s32_pgo import invT,log6
from token_field.stage1_diag import run_stage1

OUT=ROOT/"runs/s32-pgo-20261129"
READING="PGO re-anchoring integrates the loop if corrected-map suffix RMSE falls on >=4/5 cases and whole-route corrected-map ATE does not rise >5% on any case; live ATE reported separately. n=1 loop event."
TRT=OUT/"reanchor"


def check_close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-12)


def independent_score(P,G,mask,base):
    x,y=P[:,:3,3],G[:,:3,3]
    def rms(input_points,s,scored):
        xa=input_points[s].mean(0); ya=y[s].mean(0)
        rot,_=Rotation.align_vectors(y[s]-ya,input_points[s]-xa)
        err=rot.apply(x[scored]-xa)+ya-y[scored]
        return float(np.sqrt(np.sum(err*err,axis=1).mean()))
    prefix=mask&(np.arange(len(mask))<290)
    return rms(x,mask,mask),rms(base[:,:3,3],prefix,mask&~prefix)


def verify_trajectory(label,d2,new,receipt):
    z=np.load(TRT/(label+".odom.npz"))
    b=np.load(TRT/(label+".boundary.npz"))
    assert(len(z["cov"]),len(z["Z"]),len(z["native_live"]))==(351,351,352)
    assert receipt["solves"]==receipt["insertions"]==1 and receipt["solve_frame"]==300
    assert receipt["history_nodes"]==301 and receipt["graph_edges"]==301
    assert receipt["final_nodes"]==352 and receipt["final_odom_edges"]==351
    eig=np.linalg.eigvalsh(z["cov"])
    assert np.all(np.isfinite(eig)) and np.all(eig>0)
    chart=d2["camera0_from_initial_chart"]
    assert np.array_equal(chart,new["camera0_from_initial_chart"])
    native=z["native_live"]; public=chart@native
    assert np.array_equal(public,d2["live"])
    check_close(z["Z"],invT(native[:-1])@native[1:])
    assert np.array_equal(new["live"][:300],d2["live"][:300])
    for k in ("camera_factor_rows","imu_edge_times","imu_whitened","live_eta","release_t","cam0_id","t","score_valid","spin_end"):
        assert np.array_equal(new[k],d2[k]),k
    assert digest(D2/(label+".windows.jsonl"))==digest(TRT/(label+".windows.jsonl"))
    assert np.array_equal(b["native_history"],native[:301])
    assert np.array_equal(b["optimized_history"][0],native[0])
    local,world,Q=b["local"],b["world"],b["Q"]
    check_close(Q,b["optimized_history"][-1]@np.linalg.inv(native[300]))
    check_close(world[:,:9].reshape(-1,3,3),Q[:3,:3]@local[:,:9].reshape(-1,3,3))
    check_close(world[:,9:12],local[:,9:12]@Q[:3,:3].T+Q[:3,3])
    check_close(world[:,12:15],local[:,12:15]@Q[:3,:3].T)
    check_close(b["world_g"],Q[:3,:3]@b["local_g"])
    assert np.array_equal(local[:,15:],world[:,15:])
    assert set(b["active_cameras"][:,1]).issubset(set(b["node_ids"]))
    assert b["active_cameras"][-1,0]==300
    global_Q=chart@Q@invT(chart)
    check_close(new["live"][300:],global_Q@d2["live"][300:])
    od_prev=np.linalg.solve(d2["live"][300:-1],d2["live"][301:])
    od_new=np.linalg.solve(new["live"][300:-1],new["live"][301:])
    check_close(od_new,od_prev)
    vel=new["live_v_bg_ba_g"]; ref=d2["live_v_bg_ba_g"]
    assert np.array_equal(vel[:300],ref[:300]) and np.array_equal(vel[:,3:9],ref[:,3:9])
    for sl in (slice(0,3),slice(9,12)): check_close(vel[300:,sl],ref[300:,sl]@global_Q[:3,:3].T)
    check_close(new["map"][:301],chart@b["optimized_history"])
    check_close(new["map"][300:],new["live"][300:])
    assert np.array_equal(new["map_release_t"],np.maximum(new["t"],new["t"][300]))
    s=read(S31/"loop"/(label+".factor.json"))["pnp"]
    assert receipt["pnp"]==s
    L=np.array(s["covariance"]); rot=np.eye(6); rot[3:,3:]=np.array(s["T_old_current"])[:3,:3].T
    check_close(receipt["loop_cov_right"],rot@L@rot.T)
    fit=receipt["gn"]
    hist=np.array(fit["cost_history"])
    assert np.all(np.diff(hist)<0) and hist[-1]==fit["objective_final"]
    for i,(T,cost) in enumerate([(native[:301],hist[0]),(b["optimized_history"],hist[-1])]):
        Zi=np.concatenate([z["Z"][:300],np.array(receipt["loop_pose"])[None]])
        S=np.concatenate([z["cov"][:300],np.array(receipt["loop_cov_right"])[None]])
        rel=np.concatenate([np.linalg.solve(T[:-1],T[1:]),np.linalg.solve(T[36],T[300])[None]])
        E=log6(np.linalg.solve(Zi,rel))
        maha=np.sum(E*np.linalg.solve(S,E[...,None])[...,0],axis=1)
        assert np.isclose(10*np.log1p(maha/4).sum(),cost,atol=1e-7,rtol=1e-8)
        if i==0: first=float(10/(4+maha[-1]))
    endpoint=relative_error(native[300],b["optimized_history"][-1])
    return dict(raw_local_publications_bitwise=352,live_prefix_bitwise=300,all_D2_solve_logs_bitwise=True,
                six_dimensional_SPD_edges=351,smallest_covariance_eigenvalue=float(eig.min()),
                max_suffix_relative_matrix_difference=float(abs(od_new-od_prev).max()),
                window_nav_nodes=len(local),active_cameras=b["active_cameras"][:,0].tolist(),
                loop_errors=dict(before=relative_error(np.array(receipt["loop_pose"]),np.linalg.solve(native[36],native[300])),
                                 after=relative_error(np.array(receipt["loop_pose"]),np.linalg.solve(b["optimized_history"][36],b["optimized_history"][300]))),
                loop_initial_IRLS_weight=first,endpoint_motion=endpoint)


def evaluate():
    assert (OUT/"predeclared_reading.md").read_text().strip()==READING
    g,valid=run_stage1.truth("oq01")
    pre=valid&(np.arange(len(g))<290)
    rep=dict(reading=READING,protocol=(OUT/"protocol.md").read_text(),
             bitwise_control=read(OUT/"bitwise_control.json"),integrity=read(OUT/"integrity.json"),cases={})
    for k in RINGS:
        label=f"oq01_A1_{k}r"; rec=read(TRT/(label+".graph.json"))
        with np.load(D2/(label+".npz")) as old,np.load(TRT/(label+".npz")) as new:
            assert np.array_equal(old["score_valid"],valid)
            verification=verify_trajectory(label,old,new,rec)
            scores={s:{} for s in ("D2","PGO")}
            for stream in ("live","map"):
                chart=rigid_chart(old[stream][pre,:3,3],g[pre,:3,3])
                for arm,z in (("D2",old),("PGO",new)):
                    val=metrics(z[stream],g,valid,chart)
                    independent=independent_score(z[stream],g,valid,old[stream])
                    check_close([val["rigid_ate_m"],val["suffix_fixed_prefix_m"]],independent)
                    scores[arm][stream]=val
                assert scores["D2"][stream]["rpe10"]==read(D2/(label+".json"))[stream]["rpe10"]
                if stream=="map":
                    identity=metrics(old["live"],g,valid,chart)
        a,b=scores["D2"],scores["PGO"]
        ratio=b["map"]["rigid_ate_m"]/a["map"]["rigid_ate_m"]
        gain=a["map"]["suffix_fixed_prefix_m"]-b["map"]["suffix_fixed_prefix_m"]
        rep["cases"][str(k)]=dict(scores=scores,verification=verification,gn=rec["gn"],identity_anchor_in_map_gauge=identity,
            map_suffix_gain_m=gain,map_ate_change_pct=100*(ratio-1),map_guard=bool(ratio<=1.05),
            live_ate_change_pct=100*(b["live"]["rigid_ate_m"]/a["live"]["rigid_ate_m"]-1),
            PnP_error=relative_error(np.linalg.solve(g[36],g[300]),np.array(rec["loop_pose"])),
            pnp_inliers=rec["pnp"]["inliers"])
    cases=rep["cases"].values()
    wins=sum(x["map_suffix_gain_m"]>0 for x in cases); guards=sum(x["map_guard"] for x in cases)
    alt=sum(x["scores"]["PGO"]["map"]["suffix_whole_route_gauge_m"]<x["scores"]["D2"]["map"]["suffix_whole_route_gauge_m"] for x in cases)
    rep["decision"]=dict(map_suffix_wins=wins,map_ATE_guard_passes=guards,integrate=wins>=4 and guards==5,
                         whole_gauge_map_suffix_wins=alt,events=1,ring_cases=5)
    rep["source_hashes"]={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("s32_*.py"))}
    run_stage1.write(OUT/"s32_report.json",rep)
    return rep


def render(r):
    d=r["decision"]; cases=r["cases"]
    status="Integrate PGO re-anchoring" if d["integrate"] else "Hold PGO re-anchoring"
    m=[f"# S3-2 · {status}","",
       f"Corrected-map suffix RMSE fell in **{d['map_suffix_wins']}/5** cases. Whole-route corrected-map ATE passed the +5% guard in **{d['map_ATE_guard_passes']}/5**. These are five sensor configurations of one OQ01 revisit.","",READING,"","## Decision by ring count"]
    rows=[]
    for k,c in cases.items():
        a,b=[c["scores"][j]["map"] for j in ("D2","PGO")]
        rows.append([k,*[f"{s[v]:.5f}" for v in ("suffix_fixed_prefix_m","rigid_ate_m") for s in (a,b)],
                    f"{c['map_ate_change_pct']:+.3f}%","pass" if c["map_guard"] else "fail",f"{c['live_ate_change_pct']:+.3f}%"])
    table(m,["Rings","D2 map suffix m","PGO map suffix m","D2 map ATE m","PGO map ATE m","Map ATE change","Guard","Live ATE change"],rows)
    m+=["The primary suffix uses the S3-1 frozen D2 prefix gauge, [0,290), estimated separately for each ring and stream. The suffix includes all 62 frames [290,352). Whole-route ATE uses each trajectory’s own rigid fit. Restricting whole-route-aligned map residuals to the suffix gives "+str(d["whole_gauge_map_suffix_wins"])+"/5 improvements.",""]
    for stream in ("map","live"):
        m+=["## "+("Corrected map" if stream=="map" else "Live at publication")]
        rows=[]
        for k,c in cases.items():
            for arm,z in c["scores"].items():
                s=z[stream]; e=s["closure_36_300"]; pe=s["rpe10"]
                rows.append([k,arm,*[f"{s[j]:.5f}" for j in ("rigid_ate_m","suffix_fixed_prefix_m","suffix_whole_route_gauge_m")],
                            f"{e['m']:.5f}",f"{e['deg']:.5f}",f"{pe['m']:.5f}",f"{pe['deg']:.5f}"])
        table(m,["Rings","Arm","Rigid ATE m","Prefix-gauge suffix m","Route-gauge suffix m","36→300 m","36→300 °","RPE10 m","RPE10 °"],rows)
    m+=["## Effect of changing the map output convention","",
        "The middle column scores the uncorrected published poses using the same frozen map gauge. It isolates the change from lag retirement to publication before applying any PGO correction."]
    rows=[]
    for k,c in cases.items():
        baseline=c["scores"]["D2"]["map"]["suffix_fixed_prefix_m"]
        identity=c["identity_anchor_in_map_gauge"]["suffix_fixed_prefix_m"]
        pgo=c["scores"]["PGO"]["map"]["suffix_fixed_prefix_m"]
        rows.append([k,f"{baseline:.5f}",f"{identity:.5f}",f"{pgo:.5f}",f"{pgo-identity:+.5f}"])
    table(m,["Rings","D2 lag map m","D2 published m","PGO map m","PGO minus published m"],rows)
    m+=["## Pose graph and world correction","",
       "At frame 300 the graph held 301 published camera poses, 300 consecutive odometry edges and the current-to-anchor PnP edge. Node 0 fixed the gauge. PnP used the same A1 depth, case-specific causal frame-36 scale, accepted inliers and full GN covariance as S3-1. Covariances were expressed in the SE(3) right tangent, rotation then translation. All edges used the six-dimensional Student-t likelihood with ν=4. Gauss–Newton started at D2’s poses, used objective-decreasing backtracking and eliminated the chain exactly at each linearization. There was one graph solve per case and no loop factor in D2.","",
       "For every consecutive edge, the worker captured the complete postfit D2 whitened design supplied to VCE at the later exposure, with that solve’s actual sensor weights, row robustification and marginal priors. Column-equilibrated pivoted QR computes G(AᵀA)⁻¹Gᵀ for the relative-camera Jacobian G. This marginalizes the other lag coordinates and retains both endpoints’ cross-covariance. The covariance uses the later window’s joint posterior, recentered on the two published means. It approximates the cross-time error covariance of the two original live releases. Dependence between different odometry edges is omitted in this pose graph.","",
       "The global anchor left-transforms every active navigation pose, velocity and gravity vector at frame 300. Gyro and accelerometer biases keep their body-frame values. D2 continues in its local submap frame so that FEJ priors, the voxel field and physical sensor observations retain their original coordinates. The public world window supplies future releases. The corrected map uses the solved history through frame 300 and the re-anchored live publications from 301 onward. The D2 comparator uses its ordinary lag-retired map.",""]
    rows=[]
    for k,c in cases.items():
        a=c["verification"]; gn=c["gn"]; err=a["loop_errors"]
        rows.append([k,f"{a['endpoint_motion']['m']:.5f}",f"{a['endpoint_motion']['deg']:.5f}",
            f"{err['before']['m']:.5f} / {err['after']['m']:.5f}",f"{err['before']['deg']:.5f} / {err['after']['deg']:.5f}",
            gn["accepted_GN_steps"],f"{gn['objective_initial']:.6f} / {gn['objective_final']:.6f}",
            f"{a['loop_initial_IRLS_weight']:.4g} / {gn['final_loop_IRLS_weight']:.4g}"])
    table(m,["Rings","Node 300 moved m","Rotated °","Loop residual m before / after","Loop residual ° before / after","GN steps","Cost before / after","Loop IRLS weight before / after"],rows)
    m+=["## Verification","",
        "The fresh A1/8r no-loop control matched all 17 archived arrays and the full VCE log bitwise. In all five treatment replays, every local D2 camera publication, the full VCE window log, IMU residuals and camera factor counts matched the original run. All 351 odometry covariances per case were positive definite. Camera releases 0–299 stayed bitwise unchanged. Saved window snapshots verify the rigid transformation of all active navigation states, rotated velocities and gravity, and identical biases. Every consecutive post-reanchor live increment agrees with D2 to numerical precision.","",
        f"Whole-route and suffix RMSE were recomputed independently from the saved arrays. Before/after SHA-256 inventories matched all {r['integrity']['files']} protected entries. The lingbot-map interpreter ran on CPU with one BLAS thread per worker and at most two workers."]
    (OUT/"s32_summary.md").write_text("\n".join(m)+"\n")
    print(status,d,flush=True)


if __name__=="__main__":
    render(evaluate())
