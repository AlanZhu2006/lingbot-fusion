"""Dev scorer. Only this entry point reads evaluator labels and reference poses."""
import csv
import hashlib
import json
import os
import subprocess
import numpy as np
from scipy.spatial.transform import Rotation
from .verify_inputs import OUT, OQ02, RINGS, RUN, candidates, cpu, d2_path, save

METHODS=("V1","V2","V1-AND-V2")


def freeze():
    paths=[OUT/"v2_dev.json",OUT/"v2_audit_dev.json",OUT/"predeclared_reading.md"]
    paths.extend(OUT/f"v1_dev_{s}_{r}r.json" for r in RINGS if r for s in ("oq01","oq02"))
    with (OUT/"dev_verification.sha256").open("x") as f:
        for p in paths:
            p.chmod(p.stat().st_mode & ~0o222)
            f.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
    (OUT/"dev_verification.sha256").chmod(0o444)


def labels(rows):
    from token_field.oq02.evaluate import reference
    from token_field.stage3_loop.s32_pgo import invT
    prior=json.loads((OQ02/"oq02_report.json").read_text())
    result={}
    for r in RINGS:
        lookup={(e["source"],e["old"],e["query"]):e for e in prior["p2"][str(r)]["edges"]}
        assert len(lookup)==35
        for row in rows[r]:
            if row["query_session"]=="oq02":
                error=lookup[row["old_session"],row["old"],row["query"]]["error"]
                assert error is not None
                result[row["id"]]=not error["false"]
            else:
                with np.load(d2_path("oq01",r)) as f: times=f["t"][[row["old"],row["query"]]]
                gt,valid=reference(RUN/"long-oxford/raw/gt-tum.txt",times)
                assert valid.all()
                expected=invT(gt[0])@gt[1]
                delta=invT(expected)@row["T"]
                metres=np.linalg.norm(delta[:3,3])
                degrees=np.degrees(Rotation.from_matrix(delta[:3,:3]).magnitude())
                result[row["id"]]=bool(metres<=1 and degrees<=5)
    return result


def distribution(values):
    if not len(values): return None
    a=np.asarray(values)
    return dict(n=len(a),min=float(a.min()),q1=float(np.quantile(a,.25)),median=float(np.median(a)),
                q3=float(np.quantile(a,.75)),max=float(a.max()))


def summarize(selection):
    result={}
    for name in METHODS:
        eligible=[x for x in selection if x[name] is not None]
        result[name]=dict(true_accepted=sum(x[name] and x["true"] for x in eligible),
                          true_total=sum(x["true"] for x in eligible),
                          false_accepted=sum(x[name] and not x["true"] for x in eligible),
                          false_total=sum(not x["true"] for x in eligible),
                          undefined_true=sum(x[name] is None and x["true"] for x in selection),
                          undefined_false=sum(x[name] is None and not x["true"] for x in selection))
    result["log_bf"]={name:distribution([x["bf"] for x in selection if x["bf"] is not None and x["true"]==truth])
                            for name,truth in (("true",True),("false",False))}
    result["s_lidar"]=distribution([x["s"] for x in selection if x["s"] is not None])
    result["sigma_rho_m"]=distribution([x["sigma"] for x in selection if x["sigma"] is not None])
    return result


def render(report):
    combined=report["dev_tables"]["combined"]
    lines=[(OUT/"predeclared_reading.md").read_text().strip(),"","# S3-4 dev verification",""]
    viable=report["dev_viable"]
    if viable:
        lines.append("**Dev viability criterion met** by "+", ".join(viable)+".")
    else:
        lines.append("**Dev HOLD.** No verifier met the pre-declared criterion in every LiDAR ring case. The conditional dev PGO rerun and Operator 3 freeze did not trigger.")
    lines+=["","Every measurement, count, and distribution in this report is a **dev** result. Each cell gives accepted / total from the scorer’s true or false class. The OQ01 frame pair 36 → 300 contributes one instance per ring. Pooled counts repeat frame pairs across ring configurations.","",
            "| Dev rings | V1 true | V1 false | V2 true | V2 false | AND true | AND false |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    def fmt_table(d):
        for k,row in d.items():
            cells=[]
            for method in METHODS:
                a=row[method]
                for label in ("true","false"):
                    cells.append("undefined" if k=="0" and method!="V2" else f"{a[label+'_accepted']}/{a[label+'_total']}")
            lines.append("| "+k+" | "+" | ".join(cells)+" |")
    fmt_table(combined)
    lines+=["","The V1 and AND pooled denominators include the four dev LiDAR ring cases. V2 also includes dev 0r, for which V1 and the conjunction are undefined.","",
            "## Dev decision by verifier",""]
    for name,row in report["dev_reading"].items():
        lines.append(f"- **{name}**. Dev rings admitting a false edge: {', '.join(map(str,row['false_accept_rings'])) or 'none'}. Dev rings below 50% true acceptance: {', '.join(map(str,row['low_true_acceptance_rings'])) or 'none'}.")
    lines+=["","## Dev full-ray log Bayes factor","",
            "Total natural-log Bayes factors per candidate. Brackets give the first and third quartiles. The distribution pools defined dev cases only.","",
            "| Dev rings | True n | True median [Q1, Q3] | True range | False n | False median [Q1, Q3] | False range |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for k,row in combined.items():
        if k=="0": continue
        cells=[]
        for c in ("true","false"):
            s=row["log_bf"][c]
            cells.extend([str(s["n"]),f"{s['median']:,.1f} [{s['q1']:,.1f}, {s['q3']:,.1f}]",f"{s['min']:,.1f} to {s['max']:,.1f}"] if s else ["0","—","—"])
        lines.append("| "+k+" | "+" | ".join(cells)+" |")
    lines+=["","## Dev VCE state","",
            "D2’s in-use LiDAR variance component at the query spin-end solve sets σρ = 0.05√s_lidar metres. The exact per-candidate state and decisions are in dev_candidate_statistics.csv.","",
            "| Dev rings | s_lidar min / median / max | σρ min / median / max (m) |",
            "|---|---:|---:|"]
    for k,row in combined.items():
        if k=="pooled": continue
        cells=[]
        for v in ("s_lidar","sigma_rho_m"):
            s=row[v]
            cells.append("undefined" if s is None else " / ".join(f"{s[q]:.5g}" for q in ("min","median","max")))
        lines.append("| "+k+" | "+" | ".join(cells)+" |")
    lines+=["","## Dev implementation","",
       "- V1 uses prior odds 1 and accepts strictly positive total log BF. The frozen mixture uses π_out = 0.02 and the uniform new-place density on 0.7–30 m. Every in-band return from the physical ring subset of the most recent completed spin contributes, including rays without a map crossing.",
       "- The old D2 field is its cumulative LIN-SLAM field at old-keyframe lag retirement. The dev replay reproduces the archived VCE trace through that seal. Query returns use time-interpolated D2 spin-end and live camera knots, the calibrated lever arm, and the stored PnP transform into that sealed field. Query poses and spin clocks are causal.",
       "- V2 uses the original S3-0 image-coordinate split. The PnP inlier variance is RSS/(2n−6). Held-out χ² is the sum of both squared pixel residual coordinates divided by that variance, with 2h degrees of freedom for h withheld matches. Acceptance is strictly below the 0.99 χ² quantile. Finite-sample variance estimation and geometric match selection make the nominal χ² cutoff approximate.",
       "- Predictions and their integrity manifest were frozen before the scorer joined the OQ02 evaluator labels or opened the OQ01 reference. The dev false-edge definition is translation error >1 m or rotation error >5°. All thresholds and the decision rule were fixed before this study.",""]
    for label,title in (("oq02","OQ02 queries only"),("oq01","OQ01 36 → 300 only")):
        lines+=[f"## Dev {title}","",
            "| Dev rings | V1 true | V1 false | V2 true | V2 false | AND true | AND false |",
            "|---|---:|---:|---:|---:|---:|---:|"]
        fmt_table(report["dev_tables"][label])
        lines.append("")
    (OUT/"s34_dev_summary.md").write_text("\n".join(lines)+"\n")


def main():
    cpu()
    subprocess.run(["sha256sum","--strict","--quiet","-c","dev_verification.sha256"],cwd=OUT,check=True)
    rows={r:candidates(r) for r in RINGS}
    truth=labels(rows)
    v2={x["id"]:x for x in json.loads((OUT/"v2_dev.json").read_text())}
    v1={}
    for r in RINGS:
        if r:
            for s in ("oq01","oq02"):
                v1.update({x["id"]:x for x in json.loads((OUT/f"v1_dev_{s}_{r}r.json").read_text())})
    assert set(v2)==set(truth) and set(v1)=={k for k,x in v2.items() if x["ring"]}
    scored=[]
    with (OUT/"dev_candidate_statistics.csv").open("x") as f:
        writer=csv.writer(f)
        writer.writerow(["study","id","rings","n_rays","s_lidar","sigma_rho_m","log_bf","v1","fit_sigma2_px2","withheld_n","held_dof","held_chi2","held_critical","v2","v1_and_v2"])
        for k,b in v2.items():
            a=v1.get(k,{})
            va,vb=a.get("accept"),b["accept"]
            conjunction=None if va is None else va and vb
            assert va is None or va==(a["total_log_bf"]>0)
            assert vb==(b["chi2"]<b["critical"])
            scored.append(dict(query_session=b["query_session"],ring=b["ring"],true=truth[k],bf=a.get("total_log_bf"),
                               sigma=a.get("sigma_rho_m"),s=a.get("s_lidar"),V1=va,V2=vb,**{"V1-AND-V2":conjunction}))
            writer.writerow(["dev",k,b["ring"],a.get("n_rays"),a.get("s_lidar"),a.get("sigma_rho_m"),a.get("total_log_bf"),
                             va,b["sigma2_px2"],b["held"],b["held_dof"],b["chi2"],b["critical"],vb,conjunction])
    tables={}
    for group in ("combined","oq02","oq01"):
        subset=[x for x in scored if group=="combined" or x["query_session"]==group]
        tables[group]={str(r):summarize([x for x in subset if x["ring"]==r]) for r in RINGS}
        tables[group]["pooled"]=summarize(subset)
    reading={}
    for name in METHODS:
        d={r:tables["combined"][str(r)][name] for r in RINGS if r}
        false=[r for r,row in d.items() if row["false_accepted"]]
        low=[r for r,row in d.items() if 2*row["true_accepted"]<row["true_total"]]
        reading[name]=dict(false_accept_rings=false,low_true_acceptance_rings=low,viable=not false and not low)
    report=dict(study="dev",predeclared_reading=(OUT/"predeclared_reading.md").read_text().strip(),
                dev_cases=len(scored),dev_tables=tables,dev_reading=reading,
                dev_viable=[k for k,v in reading.items() if v["viable"]],
                freeze_manifest_sha256=hashlib.sha256((OUT/"dev_verification.sha256").read_bytes()).hexdigest())
    save(OUT/"s34_dev_report.json",report)
    render(report)


def figure():
    """Show every defined dev observation, including singleton false classes."""
    import tempfile
    cpu()
    subprocess.run(["sha256sum","--strict","--quiet","-c","dev_verification.sha256"],cwd=OUT,check=True)
    truth=labels({r:candidates(r) for r in RINGS})
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        os.environ["MPLCONFIGDIR"]=tmp
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(9,6.5),sharey=True,layout="constrained")
        for r,ax in zip((64,16,8,4),axes.flat):
            records=[]
            for session in ("oq01","oq02"):
                records.extend(json.loads((OUT/f"v1_dev_{session}_{r}r.json").read_text()))
            for flag,name,color in ((True,"True","#246a83"),(False,"False","#a64227")):
                x=np.sort([v["total_log_bf"] for v in records if truth[v["id"]]==flag])
                y=np.arange(1,len(x)+1)/len(x)
                ax.step(x,y,where="post",c=color,lw=1.4)
                ax.scatter(x,y,c=color,s=16 if flag else 38,marker="o" if flag else "x",label=f"{name} (dev n={len(x)})")
            ax.axvline(0,c="#333333",ls="--",lw=1)
            ax.set_title(f"Dev {r} rings",loc="left")
            ax.grid(axis="y",alpha=.2)
            ax.ticklabel_format(axis="x",style="plain")
            ax.tick_params(axis="x",labelsize=8)
            ax.legend(fontsize=8,loc="lower right")
        fig.suptitle("Full-ray log Bayes factors on dev loop candidates")
        fig.supxlabel("Dev total log Bayes factor (nats) · acceptance above zero")
        fig.supylabel("Dev empirical cumulative probability")
        fig.savefig(OUT/"dev_log_bf_distribution.png",dpi=180)
        plt.close(fig)


if __name__=="__main__":
    import sys
    {"freeze":freeze,"score":main,"figure":figure}[sys.argv[1]]()
