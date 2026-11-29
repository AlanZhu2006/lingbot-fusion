# Unseen-route test: Oxford Spires keble-college-02 -> keble-college-03 (pre-registration)

Frozen on 2026-11-29. No keble data had been downloaded or opened when this was written.

## Frozen system
This is the only system the test may use.
- **Operator 1:** D2, the exact token_field/stage1_diag code. Run it with the lingbot-map interpreter. Use online VCE, the A1 LingBot v2 visual stream, rings 64/16/8/4/0 and IMU.
- **Verifier:** the Operator 3 v1-candidate. Freeze manifest SHA-256: c422d436a41cfd61b4d72578f5fab68f39647fe2b5810bf02709e86bb6bb1f99. It is radial-calibrated point-pose V1 with BF>0 and prior odds 1.
- **Correction:** Operator 3 v3 = A3. Freeze manifest SHA-256: e443b1074d62... (the S3-8 A2 freeze) plus the S3-9 A3 manifest in runs/s39-pgo-v3-dev-20261129/operator3_v3_a3.sha256. A3 uses:
  - a joint multi-session PGO built from lagged (retired) D2 states and their joint covariances;
  - Gaussian odometry edges and Student-t loop edges;
  - the map->odom convention;
  - loop insertion when the query state retires.
- **Candidates:** every 10th published frame queries the sealed keyframes. Candidate = argmax PnP inlier count (same matcher and solver as S3-0).
- **No changes:** no code, constant or rule may change. Any infrastructure failure gets an exact rerun only.

## Readings
Written before any keble estimate or GT is opened.
- **P1:** "D2 generalises if keble-03 live ATE beats FAST-LIO2 at both 8r and 4r."
- **P2:**
  - Read on keble-03, with keble-02 as the prior session in the joint graph, and on within-keble-03 loops.
  - Reading: "Operator 3 v3 generalises if its map ATE <= D2 lagged-map ATE in >=3/4 LiDAR ring cases, its map translational RPE10 rises <=10% vs the D2 lagged map in every LiDAR case, and false-accepted edges = 0 (GT error > 1 m or > 5 deg, evaluator only)."
  - 0r has no LiDAR, so the verifier is undefined there and no loops are inserted; report it only.
- **Scoring:** GT is used only in the evaluator. All predictions are frozen and hashed before scoring. This is one test; no reruns for results.
