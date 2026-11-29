**P-A favors field- or pose-aware LiDAR covariance. P-B rejects V1-M3 under the preregistered rule.** The shared-pose verifier accepted every true dev candidate and 9 of 10 false dev candidates. The conditional PGO run and operational freeze did not trigger. All numbers below are dev.

### P-A · Full-route dependence

Both A1 64-ring replays reproduced their archived solver logs and trajectories exactly. At the nominal 1,536-return budget, correlations were:

| Dev route | Same-cell firings, pre → post | Neighbor cells, pre → post | Distant cells, pre → post | Same cell next spin, pre → post |
|---|---:|---:|---:|---:|
| OQ01 | .425 → .380 | .147 → .092 | −.004 → −.003 | .154 → .178 |
| OQ02 | .434 → .384 | .155 → .094 | −.004 → −.003 | .142 → .172 |

| Dev route | Pre-fit scalar N_eff/N, 1,536 → 6,144 | Effective cells/spin | Early → late N_eff/N at 1,536 | Pre-fit directional N_eff/N at 1,536, Rx/Ry/Rz/Tx/Ty/Tz |
|---|---|---:|---:|---|
| OQ01 | .132 [.109, .162] → .047 [.039, .058] | 147 → 156 | .103 → .168 | .045 / .024 / .046 / .066 / .059 / .063 |
| OQ02 | .114 [.094, .148] → .041 [.034, .053] | 126 → 136 | .091 → .139 | .043 / .025 / .045 / .071 / .048 / .060 |

The 6,144-return comparison changed only the measurements. With incoming LiDAR excluded, \(JP^-J^\top\) accounted for .197/.237 of observed cell variance and .753/.811 of spin-sum variance on OQ01/OQ02. **M1 occupancy-dependent excess transferred on both routes.** An early-fitted directional covariance also predicted late-route scores better than M2 common inflation on both. The pose calculation measures a contribution at the frozen linearization; the physical source of the remaining correlation is unresolved. The report gives contiguous-block 95% intervals for all six directions, both budgets and both fit stages. [Full dev dependence results](/home/asus/Research/revisit-geometry/runs/s35-lidarcorr-dev-20261129/dev_dependence_report.md)

### P-B · Frozen verifier decisions

Radial calibration used strictly earlier noncandidate spins from the same route and ring setting. Dev scales spanned 0.094–0.171 m. Each M3 integral used one shared SE(3) perturbation under the archived PnP covariance and normalized importance weights.

| Dev rings | Radial point-pose true | Radial point-pose false | Radial + M3 true | Radial + M3 false |
|---:|---:|---:|---:|---:|
| 64 | 31/33 | 0/3 | 33/33 | 3/3 |
| 16 | 32/33 | 0/3 | 33/33 | 3/3 |
| 8 | 32/33 | 0/3 | 33/33 | 2/3 |
| 4 | 33/35 | 0/1 | 35/35 | 1/1 |

**Radial calibration alone met the numerical acceptance criterion in every dev ring as a diagnostic control.** Adding shared-pose marginalization admitted false edges in every setting.

Absolute log-BF magnitudes failed the convergence check on 144/144 candidates. Independent lower bounds nevertheless established eight false-positive signs before scoring. The remaining 4-ring false edge changed sign under expanded integration; a separate post-freeze check placed its log BF above **+23.37 nats** at 99.9% confidence. The registered failure is robust to the magnitude uncertainty. [Dev verifier report](/home/asus/Research/revisit-geometry/runs/s35-v1m3-dev-20261129/dev_verifier_report.md) · [Per-candidate dev scores](/home/asus/Research/revisit-geometry/runs/s35-v1m3-dev-20261129/dev_scored_candidates.csv)

The run used local CPU only. All 1,344 protected inventory entries matched before and after, and both delivery manifests verified. [P-A manifest](/home/asus/Research/revisit-geometry/runs/s35-lidarcorr-dev-20261129/dev_delivery.sha256) · [P-B manifest](/home/asus/Research/revisit-geometry/runs/s35-v1m3-dev-20261129/dev_delivery.sha256)