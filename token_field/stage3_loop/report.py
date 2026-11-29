"""Evaluate the five D2/loop pairs after replay and verify the realized factors."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from token_field.stage3_loop.integrity import ROOT,OUT,D2,digest
from token_field.stage1_diag import run_stage1
from token_field.stage0_lingbot_v2.math_utils import trajectory_metrics

RINGS=(64,16,8,4,0)
READING="The explicit LingBot-depth PnP loop factor is integrated into the mainline if D2+loop reduces suffix [290,352) RMSE on at least 4 of the 5 ring cases and does not raise whole-route live ATE by more than 5% on any case. n=1 loop event: single-event evidence only."


def read(file):
    return json.loads(file.read_text())


def rigid_chart(x,y):
    a=x.mean(0); b=y.mean(0)
    u,_,v=np.linalg.svd((x-a).T@(y-b))
    rot=(u*np.array([1.,1.,np.linalg.det(u@v)]))@v
    return rot,b-a@rot


def rms(v):
    return float(np.sqrt(np.mean(np.sum(v*v,axis=1))))


def relative_error(target,measurement):
    delta=np.linalg.solve(target,measurement)
    return dict(m=float(np.linalg.norm(delta[:3,3])),
                deg=float(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude())))


def metrics(p,g,mask,chart):
    trajectory=trajectory_metrics(p,g,mask)
    suffix=mask&(np.arange(len(g))>=290)&(np.arange(len(g))<352)
    x,y=p[:,:3,3],g[:,:3,3]
    whole=rigid_chart(x[mask],y[mask])
    assert np.isclose(rms(x[mask]@whole[0]+whole[1]-y[mask]),trajectory["rigid_ate_m"],atol=1e-12,rtol=0)
    rel=relative_error(np.linalg.solve(g[36],g[300]),np.linalg.solve(p[36],p[300]))
    return dict(rigid_ate_m=trajectory["rigid_ate_m"],suffix_n=int(sum(suffix)),
                suffix_fixed_prefix_m=rms(x[suffix]@chart[0]+chart[1]-y[suffix]),
                suffix_whole_route_gauge_m=rms(x[suffix]@whole[0]+whole[1]-y[suffix]),
                closure_36_300=rel,rpe10=trajectory["rpe10"])


def verify_case(label,base,loop,factor):
    assert base.files==loop.files
    assert factor["insertions"]==1 and factor["active_loop_rows"]==6
    t=loop["t"]; test=t[300]
    assert test==factor["query_time"] and t[36]==factor["anchor_time"]
    assert loop["map_release_t"][36]==t[44]<test
    for key in ["t","cam0_id","map_release_t","release_t","score_valid","camera0_from_initial_chart"]:
        assert np.array_equal(base[key],loop[key]),key
    rows0,rows1=base["camera_factor_rows"],loop["camera_factor_rows"]
    assert np.array_equal(rows0[:301],rows1[:301])
    assert np.array_equal(rows0[:,[0,2]],rows1[:,[0,2]])
    assert len(t)==352
    pre_live=loop["release_t"]<test; pre_map=loop["map_release_t"]<test
    for stream,mask in [("live",pre_live),("map",pre_map)]:
        for suffix in ("","_eta","_v_bg_ba_g"):
            k=stream+suffix
            assert base[k][mask].tobytes()==loop[k][mask].tobytes(),k
    C=loop["camera0_from_initial_chart"]
    np.testing.assert_allclose(C@factor["fixed_anchor"],base["map"][36],atol=1e-12,rtol=0)
    assert np.exp(base["live_eta"][36])==factor["pnp"]["scale_m_per_unit"]
    p=factor["pnp"]
    J=np.asarray(p["projection_J"]); res=np.asarray(p["inlier_residual_px"])
    C=np.asarray(p["covariance"]); W=np.asarray(p["whitener"])
    assert J.shape==(2*p["inliers"],6) and p["dof"]==len(res)-6
    np.testing.assert_allclose((J.T@J)@C,np.eye(6)*(res@res/p["dof"]),atol=1e-10)
    np.testing.assert_allclose(W@C@W.T,np.eye(6),atol=1e-12)
    assert -.0000001<=factor["loop_redundancy"]<=6.0000001
    assert factor["group5_estimated"]==(factor["loop_redundancy"]>=1.)
    mult=factor["postfit_energy"]/factor["loop_redundancy"] if factor["group5_estimated"] else 1.
    assert factor["subsequent_covariance_multiplier"]==mult
    a=(D2/(label+".windows.jsonl")).read_bytes().splitlines()
    b=(OUT/"loop"/(label+".windows.jsonl")).read_bytes().splitlines()
    assert len(a)==len(b)
    before=int(sum(json.loads(row)["time"]<test for row in a))
    assert a[:before]==b[:before] and json.loads(b[before])["frame"]==300
    row=read(OUT/"loop"/(label+".json"))
    assert row["raw_imu_samples"]>0 and row["factor_rows"]["loop"]==6
    baseline_counts=read(D2/(label+".json"))["factor_rows"]
    for k in ("imu","visual_pose","scale_walk","physical_returns"):
        assert row["factor_rows"][k]==baseline_counts[k],k
    separation=np.linalg.norm(loop["live"][:,:3,3]-base["live"][:,:3,3],axis=1)
    return dict(live_arm_position_separation_m={str(i):float(separation[i]) for i in (299,300,301,308,320,351)},
                prefix_live_frames_bitwise=int(sum(pre_live)),prefix_map_frames_bitwise=int(sum(pre_map)),
                prefix_solve_lines_bitwise=before,window_solves=len(a),frame36_retired_at=44,
                postloop_depth_rows_changed_frames=int(np.count_nonzero(rows0[301:,1]!=rows1[301:,1])),
                ring_returns=row["factor_rows"]["physical_returns"],raw_imu_samples=row["raw_imu_samples"])


def evaluate():
    assert (OUT/"predeclared_reading.md").read_text().strip()==READING
    g,valid=run_stage1.truth("oq01")
    assert valid[36] and valid[300]
    pre=valid&(np.arange(len(g))<290)
    report=dict(reading=READING,protocol=(OUT/"scoring_protocol.md").read_text(),
                factor_protocol=(OUT/"factor_protocol.md").read_text(),cases={},
                bitwise_control=read(OUT/"bitwise_control.json"),integrity=read(OUT/"integrity.json"),
                comparison="Fresh bitwise A1/8r no-loop control followed by five loop replays against the archived D2 outputs.")
    for rings in RINGS:
        label=f"oq01_A1_{rings}r"
        factor=read(OUT/"loop"/(label+".factor.json"))
        with np.load(D2/(label+".npz")) as b, np.load(OUT/"loop"/(label+".npz")) as x:
            checks=verify_case(label,b,x,factor)
            assert np.array_equal(valid,x["score_valid"])
            scores={"D2":{},"D2+loop":{}}
            for stream in ("live","map"):
                chart=rigid_chart(b[stream][pre,:3,3],g[pre,:3,3])
                for arm,z in (("D2",b),("D2+loop",x)):
                    scores[arm][stream]=metrics(z[stream],g,valid,chart)
            for stream in ("live","map"):
                archived=read(D2/(label+".json"))[stream]
                assert scores["D2"][stream]["rigid_ate_m"]==archived["rigid_ate_m"]
                assert scores["D2"][stream]["rpe10"]==archived["rpe10"]
        ratio=scores["D2+loop"]["live"]["rigid_ate_m"]/scores["D2"]["live"]["rigid_ate_m"]
        gain=scores["D2"]["live"]["suffix_fixed_prefix_m"]-scores["D2+loop"]["live"]["suffix_fixed_prefix_m"]
        pnp={k:v for k,v in factor["pnp"].items() if k not in ("projection_J","inlier_residual_px","inliers_in_fit")}
        pnp["relative_error"]=relative_error(np.linalg.solve(g[36],g[300]),np.array(pnp["T_old_current"]))
        report["cases"][str(rings)]=dict(scores=scores,live_suffix_reduction_m=gain,live_ATE_change_pct=100*(ratio-1),
             live_ATE_guard_ok=bool(ratio<=1.05),live_suffix_improved=bool(gain>0),checks=checks,
             factor={k:v for k,v in factor.items() if k!="pnp"},pnp=pnp)
    v=report["cases"].values()
    wins=sum(c["live_suffix_improved"] for c in v)
    guard=all(c["live_ATE_guard_ok"] for c in v)
    report["decision"]=dict(live_suffix_wins=wins,ATE_guard_all=guard,
             integrate=wins>=4 and guard,events=1,ring_cases=5,
             map_suffix_wins=sum(c["scores"]["D2+loop"]["map"]["suffix_fixed_prefix_m"]<c["scores"]["D2"]["map"]["suffix_fixed_prefix_m"] for c in v),
             whole_gauge_live_suffix_wins=sum(c["scores"]["D2+loop"]["live"]["suffix_whole_route_gauge_m"]<c["scores"]["D2"]["live"]["suffix_whole_route_gauge_m"] for c in v))
    report["source_sha256"]={p.name:digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    run_stage1.write(OUT/"s31_report.json",report)
    return report


def table(lines,head,rows):
    lines.extend(["","| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|"])
    lines.extend("| "+" | ".join(str(k) for k in row)+" |" for row in rows)
    lines.append("")


def render(r):
    decision=r["decision"]; v=r["cases"]
    branch="Integrate the OQ01 loop factor" if decision["integrate"] else "Hold integration of the OQ01 loop factor"
    m=[f"# S3-1 · {branch}","",f"The frozen-gauge live suffix improved in **{decision['live_suffix_wins']}/5** ring cases. The 5% whole-route live ATE guard passed in **{sum(c['live_ATE_guard_ok'] for c in v.values())}/5**. All five cases use the same frame-36 to frame-300 revisit. They provide one event of evidence.","",READING,"","## Decision by ring count"]
    rows=[]
    for k,c in v.items():
        a=c["scores"]["D2"]["live"]; b=c["scores"]["D2+loop"]["live"]
        rows.append([k,f"{a['suffix_fixed_prefix_m']:.5f}",f"{b['suffix_fixed_prefix_m']:.5f}",f"{c['live_suffix_reduction_m']:+.5f}",
                       f"{a['rigid_ate_m']:.5f}",f"{b['rigid_ate_m']:.5f}",f"{c['live_ATE_change_pct']:+.3f}%","pass" if c["live_ATE_guard_ok"] else "fail"])
    table(m,["Rings","D2 live suffix m","Loop live suffix m","Reduction m","D2 live ATE m","Loop live ATE m","ATE change","Guard"],rows)
    m+=["The primary suffix is frames 290–351, evaluated in the rigid chart estimated once from the corresponding D2 prefix [0,290). Each pair shares that chart. Whole-route rigid ATE uses the standard D2 evaluation. With the whole-route ATE gauge, the live suffix improves in "+str(decision["whole_gauge_live_suffix_wins"])+"/5 cases. The separately scored corrected map improves in "+str(decision["map_suffix_wins"])+"/5 cases under the primary suffix convention.",""]
    sep64=v["64"]["checks"]["live_arm_position_separation_m"]
    sep4=v["4"]["checks"]["live_arm_position_separation_m"]
    m+=[f"At frame 300 the two live trajectories were {sep64['300']:.2f} m apart at 64r and {sep4['300']:.2f} m apart at 4r. By frame 320 they were {sep64['320']:.2f} m and {sep4['320']:.2f} m apart, respectively. The large suffix errors developed after insertion.",""]
    for stream in ("live","map"):
        m+=["## "+("Live at publication" if stream=="live" else "Corrected map at fixed-lag retirement")]
        rows=[]
        for k,c in v.items():
            for arm,z in c["scores"].items():
                s=z[stream]; rel=s["closure_36_300"]; rpe=s["rpe10"]
                rows.append([k,arm,*[f"{s[j]:.5f}" for j in ("rigid_ate_m","suffix_fixed_prefix_m","suffix_whole_route_gauge_m")],
                             f"{rel['m']:.5f}",f"{rel['deg']:.5f}",f"{rpe['m']:.5f}",f"{rpe['deg']:.5f}"])
        table(m,["Rings","Arm","Rigid ATE m","Prefix-gauge suffix m","Route-gauge suffix m","36→300 m","36→300 °","RPE10 m","RPE10 °"],rows)
    m+=["## Measurement and weighting","",
        "Each A1 replay uses its own live scale at frame 36 and its stored A1 LingBot depth. The matcher reads the current RGB at frame 300. It uses the S3-0 geometric filter, withheld split, EPNP RANSAC, RNG seeds and inlier minimum. The S3-0 precision reference used A8 depth and a 64-ring A8 scale. The A1 measurements below are scored directly against the relative GT pose.","",
        "Frame 36 retired at frame 44 in the eight-camera lag. At frame 300 the new factor holds its optical pose from marginalization fixed. It constrains the current optical pose through D2’s existing body-to-camera transform. The optimizer inserts one six-row Gaussian factor and carries it forward through its ordinary fixed-lag QR marginalization. The covariance is conditional on old depth, scale and the fixed anchor pose.","",
        "Whitening uses the full correlated GN covariance σ²(JᵀJ)⁻¹ from the actual PnP inliers, with σ² = SSE/(2N−6). Rotation increments are in current-camera axes and translation increments in anchor-camera axes. Both the reprojection and solver Jacobians were checked against finite differences. At insertion, a separate scale requires at least one effective residual degree of freedom from the six rows in the D2 residual projector. Repeated solves cannot add independent loop observations."]
    rows=[]
    for k,c in v.items():
        p=c["pnp"]; f=c["factor"]; err=p["relative_error"]
        rows.append([k,f"{p['scale_m_per_unit']:.5f}",f"{p['inliers']}/{p['fit']}",f"{p['sigma2_px2']**.5:.4f}",
             f"{p['held_median_px']:.4f}",f"{err['m']:.5f}",f"{err['deg']:.5f}",f"{f['loop_redundancy']:.6f}",
             "yes" if f["group5_estimated"] else "no",f"{f['subsequent_covariance_multiplier']:.6g}"])
    table(m,["Rings","Old m/unit","Inliers/fit","σ px","Held median px","PnP error m","PnP error °","Effective df","VCE group 5","Cov multiplier"],rows)
    estimates=[c["factor"]["subsequent_covariance_multiplier"] for c in v.values() if c["factor"]["group5_estimated"]]
    if estimates:
        m.append(f"At frame 300 every case used the nominal inlier covariance. On subsequent solves, {len(estimates)}/5 cases qualified for a separate variance scale. Their covariance multipliers ranged from {min(estimates):,.2f} to {max(estimates):,.2f}. These estimates reflect disagreement conditional on the fixed anchor and old geometry.")
    n=r["integrity"]["files"]
    first=v["8"]["checks"]; sample=v["8"]["scores"]["D2"]["live"]
    m+=["","## Verification","",
        f"The fresh no-loop A1/8r control reproduced all 17 archived arrays and the complete VCE window log byte for byte. Each treatment matched its own D2 control across all {first['prefix_live_frames_bitwise']} earlier live releases, all {first['prefix_map_frames_bitwise']} earlier map releases and all earlier solve logs. The D2 comparison trajectories are the original archived outputs. All cases used IMU, the same {sample['suffix_n']} suffix frames and {sample['rpe10']['n']} 10 m pairs.","",
        f"The lingbot-map interpreter ran CPU replays with one BLAS thread and at most two workers. The protected before/after manifests matched all {n} entries. The JSON report contains per-case measurements, covariance matrices and causal checks. Each factor receipt retains its inlier indices, residuals and reprojection Jacobian."]
    (OUT/"s31_summary.md").write_text("\n".join(m)+"\n")
    print(branch,decision,flush=True)


if __name__=="__main__":
    render(evaluate())
