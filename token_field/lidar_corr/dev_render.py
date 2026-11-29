"""Human-readable dev findings; JSON and per-spin sufficient statistics support reanalysis."""
from dev_common import PA,guard
import json
import numpy as np

def fmt(q):
    a,l,h=q
    return f"{a:.3f} [{l:.3f}, {h:.3f}]"
def main():
    data={s:json.loads((PA/f"dev_{s}_results.json").read_text())["results"] for s in ("oq01","oq02")}
    lines=["# Dev LiDAR dependence study","",
        "All counts, distances, estimates, budgets, intervals and comparisons below are dev. Each route used frozen A1 64-ring D2. Scalar estimates use signed, nominally standardized innovations before Student weighting. Pose-score estimates use D2's Student estimating equation. Brackets contain contiguous 64-spin moving-block 95% intervals with 399 replicates. Early and late split the observed physical spins chronologically in half.","",
        "**The dev data favor field- or pose-aware covariance.** Occupancy predicts additional same-cell variance on both routes. The directional model fitted on the early half better predicts the late-half pose-score covariance on both routes and both budgets. The same physical cell also carries residual correlation between successive spins after fitting. A shared scalar loses this information. The conditional pose covariance explains much of the variance of the signed spin sum, with a smaller contribution to the average cell variance. Attribution of the remaining spatial dependence to a particular physical noise source remains open.","",
        "## Dev scope and controls","",
        "The archived 1,536 sample is preserved exactly. The observer extends it uniformly without replacement from the complement to 6,144. The native D2 solver and field receive only the original sample. The high-budget post-fit measurement uses the pose fitted with the nominal sample. Both full solver traces, live/map, spin states and saved IMU rows match the archived results byte for byte. The first two physical spins provide D2's bootstrap. Only the first appearance of each new factor contributes.","",
        "World-grid keys identify cross-spin repeats. The near statistic includes distinct cells with centroids in (0.20, 0.40] m. Distant pairs exceed 2 m. Same-cell FIRING pairs share an interval, centroid and normal. Standardization for an individual firing replaces the cell's 1/n return variance term by 1. Pair correlations remove spin means. The permutation preserves representative ring, 5 m range bin and absolute-incidence quartile. Full JSON includes the ≤0.20 m, angular and lag-eight results.","",
        "## Dev pair correlation and scalar effective fraction","",
        "| Dev route | Dev budget | Fit | Same-cell firings | Neighbor cells | Distant cells | Same cell, next spin | Cell ESS/N | Mean effective cells/spin |","|---|---:|---|---|---|---|---|---|---:|"]
    for s,R in data.items():
        for key,v in R.items():
            ph,b=key.split("_");a=v["full"];k=a["stats"]
            vals=[fmt(k[n]) for n in ("same_cell","h_to_2h","distant_gt_2m","same_cell_lag1","cell_ess_fraction")]
            lines.append("| "+" | ".join([s,b,ph,*vals,f"{a['cell_rows']/a['spins']*k['cell_ess_fraction'][0]:.1f}"])+" |")
    lines+=["","## Dev pose direction, temporal split and nested sample","","Rigid rotation is in the local world chart about the spin-end origin. Translation is in the same chart. Each column below is the independent-row robust score variance divided by the spin-clustered variance. The sorted generalized eigenmode fractions, including intervals, are provided in the JSON. Scalar ESS/N uses the globally centered sum within each spin.","",
            "| Dev route | Dev budget | Fit | Rx | Ry | Rz | Tx | Ty | Tz | Early scalar | Late scalar |","|---|---:|---|---|---|---|---|---|---|---|---|"]
    for s,R in data.items():
        for key,v in R.items():
            ph,b=key.split("_")
            vals=[fmt(v["full"]["stats"]["ess_"+k]) for k in ("rx","ry","rz","tx","ty","tz")]
            vals.extend(fmt(v[p]["stats"]["cell_ess_fraction"]) for p in ("early","late"))
            lines.append("| "+" | ".join([s,b,ph,*vals])+" |")
    lines+=["","## Dev predicted pose contribution","","At the pre-fit state the observer removes every LiDAR interval from the arriving spin, retains earlier factors and their marginalized priors, and uses the upcoming VCE scales. A column-scaled pivoted QR yields the full joint covariance of the relevant endpoint poses, including cross-interval blocks. For a standardized cell Jacobian J, the observer contracts J Pminus J-transpose without building a dense cell-by-cell matrix. Trace and spin-sum ratios compare model-predicted to observed centered residual energy. They are diagnostics of the frozen linearization. Pose terms apply only pre-fit. Reserved zero entries in post-fit JSON pose fields mean inapplicable.","",
            "| Dev route | Dev budget | Mean predicted cell variance | Predicted / observed cell variance | Predicted / observed spin-sum variance | Neighbor covariance observed / predicted | Lag-one matched correlation pre / post |","|---|---:|---|---|---|---|---|"]
    for s,R in data.items():
        for b in (1536,6144):
            key=f"pre_{b}";u=R[key]["full"]["stats"]
            moments=np.zeros(4)
            for p in sorted(PA.glob(f"dev_{s}_through_*.npz")):
                with np.load(p) as z:moments+=z[key+"_pair"][:,2].sum(0)
            n,t,_,p=moments
            obs=p/n-(t/n)**2
            lines.append("| "+" | ".join([s,str(b),*[fmt(u[k]) for k in ("pose_diag_mean","pose_trace_over_observed_energy","pose_spin_sum_over_observed_variance")],f"{obs:.3f} / {u['pose_neighbour_cov'][0]:.3f}",f"{u['same_cell_lag1'][0]:.3f} / {R[f'post_{b}']['full']['stats']['same_cell_lag1'][0]:.3f}"])+" |")
    lines+=["","## Dev early-to-late model comparison","","The dev occupancy comparison predicts late cell-mean scatter using the early marginal firing variance at each exact count. Its alternative also uses the early measured design effect at that count. Positive values favor occupancy dependence. The score-covariance comparison whitens each half by its independent-score Cholesky factor and measures Gaussian covariance divergence on the late half. Smaller values indicate closer prediction. These comparisons do not measure a new tracking trajectory.","",
            "| Dev route | Dev budget | Early-fitted occupancy log-score gains at counts 2 / 3 / 4 (nats/cell) | Late covariance divergence, scalar / directional |","|---|---:|---|---|"]
    for s,R in data.items():
        for b in (1536,6144):
            t=R[f"pre_{b}"]["transfer"]
            gain=" / ".join(f"{x:.3f}" for x in t["occupancy_train_to_late_logscore_gain_per_cell_by_count"][1:])
            lines.append(f"| {s} | {b} | {gain} | {t['late_gaussian_covariance_excess_scalar']:.3f} / {t['late_gaussian_covariance_excess_directional']:.3f} |")
    lines+=["","The protected-input inventory covers the baseline source and run directories. Replay configuration, all statistics and numerical controls are in token_field/lidar_corr. The JSON records each route, budget, fit stage and temporal half. Compressed dev chunks preserve the per-physical-spin sufficient statistics used for every estimate."]
    guard()
    with (PA/"dev_dependence_report.md").open("x") as f:f.write("\n".join(lines)+"\n")
if __name__=="__main__":main()
