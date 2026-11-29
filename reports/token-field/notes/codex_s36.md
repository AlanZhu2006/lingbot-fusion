**S3-6 dev FAIL.** The frozen verifier accepted **128 true and zero false edge instances** across both routes. On OQ02, corrected-map ATE rose in all four LiDAR settings, and both RPE10 components exceeded the allowed 10% increase in every setting. The preregistered rule does not license an unseen-route test.

**Operator 3 v1-candidate verifier** was frozen before scoring. All 144 dev LiDAR log-BFs reproduced the S3-5 radial point-pose control exactly. The freeze manifest SHA-256 is `c422d436a41cfd61b4d72578f5fab68f39647fe2b5810bf02709e86bb6bb1f99`. [Freeze manifest](/home/asus/Research/revisit-geometry/runs/s36-v1rad-pgo-dev-20261129/operator3_v1_candidate_verifier.sha256) · [Preregistered reading](/home/asus/Research/revisit-geometry/runs/s36-v1rad-pgo-dev-20261129/dev_preregistration.md)

All table values are **dev**. T/F counts accepted true/false edges. RPE10 changes are translation/rotation relative to D2. Quarter RMSEs are for the corrected map, in route order.

| Route | Rings | Accepted T/F | D2 → corrected ATE (m) | RPE10 change (%) | Corrected quarter RMSEs (m) |
|---|---:|---:|---:|---:|---|
| OQ02 | 64 | 30/0 | 0.670 → 0.687 | +61.62 / +55.35 | 1.016 / 0.227 / 0.515 / 0.718 |
| OQ02 | 16 | 31/0 | 0.503 → 0.637 | +87.85 / +74.36 | 0.957 / 0.212 / 0.496 / 0.630 |
| OQ02 | 8 | 31/0 | 0.174 → 0.348 | +167.33 / +62.51 | 0.432 / 0.099 / 0.400 / 0.358 |
| OQ02 | 4 | 32/0 | 0.303 → 1.084 | +16.74 / +19.62 | 1.545 / 0.529 / 0.983 / 1.016 |
| OQ02 | 0 | 0/0 | 6.880 → 6.880 | 0 / 0 | 9.779 / 4.104 / 5.173 / 6.917 |
| OQ01 | 64 | 1/0 | 0.656 → 0.146 | +60.47 / +28.82 | 0.167 / 0.118 / 0.136 / 0.159 |
| OQ01 | 16 | 1/0 | 0.591 → 0.135 | +58.54 / +34.78 | 0.151 / 0.124 / 0.127 / 0.134 |
| OQ01 | 8 | 1/0 | 0.354 → 0.108 | +48.88 / +44.04 | 0.107 / 0.082 / 0.129 / 0.110 |
| OQ01 | 4 | 1/0 | 1.041 → 0.449 | +11.85 / +9.30 | 0.287 / 0.416 / 0.344 / 0.656 |
| OQ01 | 0 | 0/0 | 3.389 → 3.389 | 0 / 0 | 3.778 / 4.048 / 3.248 / 2.205 |

OQ02 accepted five within-session edges per LiDAR setting and 25, 26, 26 and 27 cross-session edges respectively. On OQ01, the single 36→300 loop improved ATE in every LiDAR setting, while translation RPE10 rose beyond the limit each time. At zero rings the verifier was undefined, zero loops were inserted, and both trajectories matched D2 exactly.

The CPU-only run verified all 1,344 protected entries. The full report includes D2 quarter RMSEs alongside the corrected values. [Dev report](/home/asus/Research/revisit-geometry/runs/s36-v1rad-pgo-dev-20261129/dev_report.md) · [Per-edge decisions](/home/asus/Research/revisit-geometry/runs/s36-v1rad-pgo-dev-20261129/dev_edges.csv) · [Integrity receipt](/home/asus/Research/revisit-geometry/runs/s36-v1rad-pgo-dev-20261129/dev_integrity.json)