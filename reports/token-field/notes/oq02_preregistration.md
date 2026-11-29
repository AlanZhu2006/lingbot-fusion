# OQ02 held-out evaluation — pre-registration (frozen 2026-11-29, before any OQ02 estimate or GT is opened)

## Frozen methods
- Operator 1 = D2, the exact token_field/stage1_diag code with online VCE. It must run under the lingbot-map env interpreter. No code or constant changes.
- Loop = LingBot v2 depth + the fixed RGB matcher + PnP, with GN covariance from inliers. This is the S3-0/S3-1 solver.
- Correction = the S3-2 keyframe PGO + rigid live re-anchor, with no Helmert scaling.

## P1 — Operator 1 generalisation (OQ02 alone, A1, 64/16/8/4/0r with IMU)
Report live and map rigid ATE and RPE10.

FAST-LIO2 runs on OQ02 with the existing ring-sweep tooling (token_field/bench/run_fastlio_ring_sweep.py), using the same rings.

Reading: "D2 generalises to a held-out LiDAR route if OQ02 live ATE beats FAST-LIO2 at both 8r and 4r (as on OQ01). Dense rings (64r/16r) are reported descriptively."

## P2 — multi-loop correction (within OQ02 and cross-session OQ01 -> OQ02)

### Candidates
- Every 10th published OQ02 frame t queries sealed keyframes. These are OQ02 frames that left the lag at least 64 frames earlier, plus every 10th OQ01 frame.
- The candidate is argmax PnP inlier count. There is no radius and no top-k.

### Acceptance
- Accept a candidate iff its PnP reprojection residuals pass a chi-square test at the 0.99 level. Use the inlier dof and the residual whitening from the matcher's pixel noise. That pixel noise is estimated once per frame pair by VCE on the PnP residuals, so there is no hand pixel sigma.
- Reject all other candidates.
- Each accepted edge is inserted once.

### Cross-session frame
- The OQ01 D2 map is a fixed prior subgraph.
- The first accepted cross-session edge initialises the OQ01->OQ02 transform. Later edges refine it in the PGO.

### Reporting
- Metrics: corrected-map whole-route ATE, suffix-free per-segment RMSE (OQ02 split into 4 equal-length quarters), RPE10, accepted edges, false edges (GT error > 1 m or > 5 deg, evaluator only).
- Reading: "Operator 3 v1 is adopted if corrected-map ATE falls vs D2 on >=4/5 ring cases, RPE10 does not rise >10% on any case, and false-accepted edges = 0. Otherwise HOLD."

## Rules
- GT only in the evaluator.
- Each arm runs once.
- No result-driven reruns.
- Infrastructure failures are rerun exactly, and never attributed to the method.
