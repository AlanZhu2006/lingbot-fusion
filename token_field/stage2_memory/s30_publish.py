"""Render the S3-0 event-level report from sealed predictions and CPU scores."""
from pathlib import Path
import json
from .s30_io import OUT,EVENTS,READING,read,write,sha
from .s30_eval import cold_diagnosis,METRICS


def fmt(x,n=3):
    return "—" if x is None else f"{x:.{n}f}"


def table(lines,headers,rows):
    lines.extend(["","| "+" | ".join(headers)+" |","|"+"|".join("---" for _ in headers)+"|"])
    lines.extend("| "+" | ".join(str(x) for x in r)+" |" for r in rows)
    lines.append("")


def paired(t,k):
    row=t["paired"][k]["arm"]
    return " / ".join(fmt(x,4 if k in ("normalized","translation_m") else 3) for x in row) if row[0] is not None else "—"


def decision(rep):
    signals={}
    for selector in ("R","O"):
        signals[selector]={}
        for e in ("E1","E3"):
            t=rep["tables"][f"{e}/grid/{selector}/joint"]
            d=rep["tables"][f"{e}/grid/{selector}/D"]
            signals[selector][e]=dict(rotation_delta=t["paired"]["rotation_deg"]["delta_quantiles"][0],
                normalized_delta=t["paired"]["normalized"]["delta_quantiles"][0],
                failures=sum(t["failures"].values()),matched_D_failures=sum(d["failures"].values()))
    gate={s:all(x["rotation_delta"]<0 and x["normalized_delta"]<0 and x["failures"]<=x["matched_D_failures"]
                for x in v.values()) for s,v in signals.items()}
    pnp={e:rep["tables"][f"{e}/grid/R/PnP"]["paired"]["rotation_deg"]["n"] for e in ("E1","E3")}
    if gate["R"]:
        branch="Review wrong-history and order controls for one-anchor replay"
    elif gate["O"]:
        branch="Investigate retrieval"
    else:
        branch="Hold one-anchor replay"
    return dict(branch=branch,blind_joint=gate["R"],oracle_only=gate["O"] and not gate["R"],
                event_evidence=signals,pnp_scored_on_priority_events=pnp,pnp_first_Hilti_factor=False,
                reason="Blind and oracle joint rotation worsen on E1. PnP returns no blind Hilti grid poses. OQ01 is one precision control.")


def publish():
    rep=read(OUT/"score_tables.json"); rep["decision"]=decision(rep)
    rep["cold"]=cold_diagnosis()
    for diag in rep["diagnosis"].values():
        raw=diag.pop("raw_B")
        diag["unaligned_B_angular_RPE10_deg"]=raw["rpe10_deg"]
        diag["matched_10m_pairs"]=raw["pairs"]
    sched=read(OUT/"schedule.json")
    gpu=read(OUT/"gpu.json") if (OUT/"gpu.json").exists() else None
    times=read(OUT/"ten_clip_timing.json")
    stall=read(OUT/"gpu_stall.json") if (OUT/"gpu_stall.json").exists() else None
    rep["execution"]=dict(gpu="local NVIDIA GeForce RTX 4090, cuda:0",cap_s=5400,timed_ten=times,
        physical_clips=len(list((OUT/"clips").glob("*.npy"))),logical_clip_reads=len(sched["rows"]),
        old_geometry_records=len(sched["geometry"]),gpu_completion=gpu,stall=stall,
        cleanup=read(OUT/"gpu_cleanup.json") if (OUT/"gpu_cleanup.json").exists() else None,
        fresh_cold_sessions=[s for s in ("Jul","Dec1","Dec2") if (OUT/f"cold_{s}.npy").exists()],
        disposition="Short clips, old-only geometry and PnP complete. Local CUDA stopped advancing during the first cold stream." if stall else "Complete")
    prog=Path(__file__).parent
    rep["source_hashes"]={p.name:sha(p) for p in sorted(prog.glob("s30_*.py"))}
    rep["sealed_files"]={f:sha(OUT/f) for f in ("predeclared_reading.md","input_hashes.json","queries.json","schedule.json",
             "old_metric_records.json","metric_input_provenance.json","predictions.json","scores.json","image_support.json",
             "scoring_conventions.md")}
    rep["metric_sources"]=dict(E1="GT-A scale (privileged)",E2="July D2 old live camera baselines",
                                      E3="GT-A scale (privileged)",E4="GT-A scale (privileged)",
                                      OQ01="archived LingBot A8 geometry and anchor-time D2 scale")
    rep["metric_order"]=list(METRICS)
    rep["method"]=(OUT/"scoring_conventions.md").read_text()
    rep["metric_order_note"]="All paired quantile arrays are [median,p90]. Delta_quantiles is arm minus matched D on the metric-specific intersection. Paired_difference is the distribution of per-query differences."
    rep["hilti_D2_July"]=dict(live_m=.984,map_m=.968)
    rep["evaluator_scope"]="Oracle/sentinel addresses and privileged A-only scale are frozen in evaluator products. Blind retrieval reads the previous D pose. No inference path reads any GT pose."
    rep["oq_pnp"]=next(p["solver"] for p in read(OUT/"predictions.json") if p["id"]=="OQ01_fixed_fixed_300" and p["arm"]=="PnP")
    lines=["# S3-0 · Explicit loop measurement","","**Decision — hold one-anchor replay.** On E1 blind joint rotation rose from 28.16° to 86.58° while normalized translation fell from 1.864 to 1.476. On E3 both improved, from 20.46° to 12.66° and from 0.852 to 0.666. Both event grids returned a joint pose on every query. The oracle also lost rotation on E1. PnP produced zero poses on the blind Hilti grid and reproduced the OQ01 precision control at **0.02184 m / 0.07972°**.","",READING,"",
           "## CPU diagnosis","",
           "All fits use rectified camera centres. Scales are metres per D model unit. Each B refit is diagnostic. The angular columns give RMS rotation error over identical within-B 10 m GT-travel pairs. A common gauge rotation cancels from each relative rotation."]
    rows=[]
    for e,d in rep["diagnosis"].items():
        fits=d["fits"]; rr=[fits[s] for s in ("frozen_A","rigid_B_fixed_sA","full_B")]
        rows.append([e,d["covered_A"],d["covered_B"],fmt(d["s_A"]),fmt(d["s_B"]),
                *(fmt(r["rmse_m"]) for r in rr),d["matched_10m_pairs"],
                " / ".join(fmt(v) for v in [d["unaligned_B_angular_RPE10_deg"]]+[r["rpe10_deg"] for r in rr])])
    table(lines,["Event","A GT","B GT","sA","sB","Frozen A RMSE m","B rigid, sA m","B Sim(3) m","Pairs","Raw / A / B rigid / B Sim(3) RPE °"],rows)
    lines+=["E1 loses most of its position error under rigid registration. On E2 the B scale is 2.56× the A scale and the full refit still leaves 6.76 m RMSE. E3 and E4 retain about 9.7 m after the full B refit.","","### Cold initialization on the same images",""]
    if stall:
        lines+=["The local CUDA job stalled in July, near local frame 203–204. No complete local cold array was committed. Two archived S2 D streams start with exactly the requested B images and fresh model state. Their saved causal prefixes provide the identical-image comparison for July and Dec1. E3 and E4 share the single unavailable Dec2 cold stream. The local GPU failure occurred after the loop predictions and old geometry were durable.",""]
    rows=[]
    for e,c in rep["cold"].items():
        v=c["sim3"] or {}
        rows.append([e,c["session"],c["origin"],len(c["rpe_pairs_local_B"]),fmt(c["scale"]),fmt(v.get("rmse_m")),
                     fmt(c["raw_rotation_deg"]),fmt(v.get("rpe10_deg"))])
    table(lines,["Event","B","Cold source","D-matched pairs","sCold","B Sim(3) RMSE m","Cold raw RPE °","Cold refit RPE °"],rows)
    lines+=["Hilti D2 July is 0.984 m live / 0.968 m map. That fused run supplies old metric baselines on E2.","","## Retrieval and image coverage","",
            "Legacy source counts show where the saved S2 selectors actually read. Entries are pure A / seam / pure B / missing."]
    rows=[]
    for e,d in rep["logged_source_audit"].items():
        c=rep["coverage"][e]; row=[e,c["all_B"],c["covered_B"]]
        for sel in ("R","O"):
            for scope in ("all","GT_covered"):
                x=d[sel][scope]; row.append(" / ".join(str(x.get(k,0)) for k in ("pure_A","seam","pure_B","missing")))
        rows.append(row)
    table(lines,["Event","All B","B GT","Legacy R all","Legacy R GT","Legacy O all","Legacy O GT"],rows)
    lines+=["The new grid has 150 Hilti queries and 149 GT-covered query poses. Co-facing requires ≤1 m and ≤45° between optical axes. Opportunity counts eligible sealed A frames at each query. Match support means at least one geometric match survived the existing RGB matcher. Image support uses every addressed query, including those outside GT coverage.",""]
    rows=[]
    for e,c in rep["coverage"].items():
        for sel,x in c["grid"].items():
            opp=x["eligible_opportunity"]
            rows.append([e,sel,f"{x['query_GT']}/{x['grid']}",f"{x['pure_A']}/{x['grid']}",
                         f"{opp}/{x['query_GT']}",f"{x['coface4']}/{x['query_GT']}",
                         f"{x['coface4']}/{opp}" if opp else "— (0 opportunities)",
                         f"{x['coface16']}/{x['query_GT']}",f"{x['any4_match']}/{x['addressed']}",f"{x['anchor_match']}/{x['addressed']}"])
    table(lines,["Event","Selector","GT / grid","Pure A / grid","Opportunity / GT","Selected 4 / GT","Selected 4 / opportunity","Selected 16 / GT","Image any 4 / addressed","Anchor matches / addressed"],rows)
    rows=[]
    for e,c in rep["coverage"].items():
        s=c["sentinel"]; rows.append([e,f"{c['covered_B_any_eligible_cofacing']}/{c['covered_B']}",f"{s['anchor']} → {s['query']}","1/1" if s["coface_anchor"] else "0/1",str(s["matches"][-1])])
    table(lines,["Event","All eligible co-facing B / B GT","Fixed sentinel old → local B","Sentinel co-facing","Anchor matches"],rows)
    lines+=["E4 has zero co-facing oracle four-keyframe selections on its 38 grid queries and one co-facing fixed sentinel. Blind OQ01 retrieval independently selected block 24–39 at frame 300 (1/1).","",
            "## Measurement errors","",
            "Each error cell gives median / p90 on the intersection with its physical matched D. Δ50 gives the differences of those medians, arm minus D, in column order. The JSON also gives paired D quantiles, p90 differences and per-query difference quantiles. Counts give returned, scoreable rotation / direction / normalized / metre errors. Missing old GT can reduce normalized coverage even with valid endpoints. The success denominator includes endpoint-covered solver failures. Fail lists all requests, including uncovered queries. No scored row had a zero baseline or undefined direction.","",
            "Grid controls use eight evenly spaced blind queries per event. The control D, joint and PnP rows repeat their grid subset for comparison. Wrong / D_wrong / PnP_wrong use the replacement’s physical endpoints. Wrong_claimed assigns the same prediction to the intended anchor. Native uses eight old arrivals followed by four causal frames. Swap exchanges the two four-frame groups and remaps the original endpoints.","",
            "Normalized translation uses the RMS over the six old–old baselines measured separately in each chart. Direction preserves vector sign (0–180°). For metric translation the common target baseline is frozen from old observations. The joint model’s predicted old–old distances can depend on all eight input images. June and Dec1 metric scores use the privileged GT-A scale, July uses D2 old-only live camera centres, and OQ uses D2’s scale at the anchor and archived LingBot geometry. Success requires ≤0.5 m and ≤5°. The fixed PnP comparator uses the existing split, EPNP RANSAC and inlier count. Held-out residuals are diagnostic. No graph update was applied.",""]
    rank={"D":0,"joint":1,"PnP":2,"native":3,"swap":4,"wrong_claimed":5,"D_wrong":6,"wrong":7,"PnP_wrong":8}
    for e in EVENTS:
        lines.append("### "+e+" · "+" → ".join(EVENTS[e]))
        rows=[]
        group=[]
        for key,x in rep["tables"].items():
            ev,scope,sel,arm=key.split("/")
            if ev!=e: continue
            if scope=="grid" and arm not in ("D","PnP","joint"): scope="control"
            scopes=["grid","control","fixed","retrieval","sentinel","contiguous"]
            group.append((scopes.index(scope),sel!="R",rank[arm],scope,sel,arm,x))
        for _,_,_,scope,sel,arm,x in sorted(group,key=lambda z:z[:3]):
            paired_m=x["paired"]
            counts="/".join(str(paired_m[m]["n"]) for m in METRICS)
            med=" / ".join(fmt(paired_m[m]["delta_quantiles"][0]) for m in METRICS)
            fails=", ".join(f"{v} {k}" for k,v in x["failures"].items()) or "0"
            rows.append([scope,sel,arm,x["attempts"],counts,*[paired(x,k) for k in METRICS],med,
                         f"{x['success']}/{x['metric_denominator']}",fails])
        table(lines,["Scope","Sel","Arm","Req","n per metric","Rot °","Direction °","Norm","Vector m","Δ50 R / dir / norm / m","Metric success","Fail"],rows)
    lines+=["## Controls and event-level reading","",
            "On the eight E3 blind controls, correct history gave 12.35° median rotation and 1.052 normalized error. Misassigning the wrong-history output to the intended anchor gave 44.99° and 2.020. Swapping block order gave 12.49° and 0.462. On E1 the corresponding correct / wrong-claimed / swapped rotations were 115.47° / 125.75° / 118.68°. E1’s rotation loss persists under both clip orderings. The eight-query E3 subset and its full grid differ on normalized translation. E3 and E4 reuse Dec2 and do not constitute independent B recordings.","",
            "The E3 co-facing sentinel reached 0.141 m and 2.877° with joint inference. Its ten image matches gave insufficient PnP split support. OQ01 PnP had 171 matches, 135 fit points, 129 inliers, and 0.409 px median reprojection error on the 36 withheld points. OQ establishes precision where the matcher has support. Across the blind Hilti grid, PnP produced 0/150 measurements (0/149 GT-covered).","",
            "**Descriptive 50% tally.** Simultaneous halving of median rotation and normalized translation occurred on 0/5 blind events and 1/5 oracle/fixed events (E3). Using metric translation gives the same counts. The fifth entry is the single fixed OQ01 pair.","","## Execution and provenance",""]
    lines += [f"The local 4090 evaluated {len(sched['rows'])} logical clip reads in {rep['execution']['physical_clips']} distinct physical forwards, reusing identical frame sequences. A single separate real-image warmup preceded ten retained timed clips ({times['frames']} frames in {times['sum_s']:.3f} s, {times['frames']/times['sum_s']:.1f} frames/s). Timing includes PNG decoding, reset, camera head and synchronization. All {len(sched['geometry'])} Hilti old-only geometry records and all required PnP attempts were saved. The first eight arrivals shared a prefix, the sliding window was 64, the resolution was 512×288, and all clip/cache clocks started fresh.",""]
    if stall:
        lines+=[f"The GPU job received a termination signal at {stall['elapsed_before_termination_s']/60:.2f} minutes under the 90-minute cap. A subsequent read-only GPU query timed out. No GPU reset or other-process action was taken. The main inference thread exited. A process-cleanup thread remained visible after SIGKILL, so GPU release time is unverified.",""]
    lines+=["The run directory contains the verbatim reading, input hashes, immutable query and clip schedules, old-scale records, poses, depth, solver outcomes and per-query scores. Source hashes and all report table definitions are in s30_report.json. Output file digests are in outputs.sha256."]
    # These two derived views can be refreshed without rerunning inference or scoring.
    for name,content in [("s30_report.json",json.dumps(rep,indent=2,allow_nan=False)+"\n"),
                         ("s30_summary.md","\n".join(lines)+"\n")]:
        target=OUT/name
        temp=target.with_suffix(".tmp")
        temp.write_text(content)
        temp.replace(target)


if __name__=="__main__":
    publish()
