# lingbot-fusion Architecture v3 (evidence-backed, 2026-11-29)

Mainline: LingBot-Map v2 / ABot + SLAMFormer-inf + TTT + LIN-SLAM. The design rule is no gating and no tuned thresholds. Every weight comes from a likelihood or a variance-component estimate.

## 1. One primitive

The map is a set of submaps. Each submap is S_k = (A_k in SE(3), z_k, R_k):

| Term | Content | Evidence |
|---|---|---|
| A_k | Rigid anchor. Loop corrections move whole submaps through a pose graph, not through the fixed lag. | S3-1, S3-2 |
| z_k | LIN-SLAM metric field: first-return ray likelihood plus LiDAR band writes. Geometry is stored explicitly. | T0, T1 |
| R_k | Compact place record: keyframe RGB, LingBot depth with scale provenance, and optionally merged KV (k-means, 18-72 slots/frame). | S2-1, S2-2, S3-0 audit |

Why geometry is explicit:
- T0 (training-free): token content had no effect. True minus permuted was +0.008 / -0.065 cm, with CIs including 0.
- T1 (learned shared readout, disjoint-scene training): true tokens beat shuffled tokens. They did not beat an equal-capacity geometry-only readout; all T-G CIs include 0.
- Conclusion: LingBot/ABot tokens carry no transferable metric geometry beyond what depth already provides.

## 2. Operators

### Operator 1: tracking (frozen at D2)

- Fixed-lag square-root MAP over Forster IMU preintegration, LiDAR first-return rays against z_k, LingBot v2 visual pose and depth rows, and a latent log-scale.
- Weights come from online Helmert/Forstner VCE with four groups and no hand constants.
- OQ01 live ATE: 0.35-1.04 m.
  - 8r and 4r beat FAST-LIO2 (11.96 / 13.71 m).
  - 64r still trails (0.66 vs 0.056 m).
- Hilti 0r+IMU: 0.984 / 0.968 m.

Known gaps:
1. The IMU kinematic variance is about 75x the datasheet. These causes are excluded:
   - sensor white noise (the measured density matches the datasheet);
   - an IMU-factor code bug (D7 chi2 is about 1 after the zero-order-hold correction);
   - time sync (D5);
   - per-spin rigid common-mode (D8, which was non-identifiable).
2. Raising the ray budget diverges at 64r (D4-a).

### Operator 2: memory write

- The explicit record R_k is written when frames leave LingBot's 64-frame window.
- Inference-time TTT is closed. These formulations were all negative:
  - Phase 1 per-cell GN;
  - monocular history_write;
  - S2-1 closed-form residual-V, which lost to k-means merge at equal bytes (Hilti +1.1 / +1.6 m).
- The only remaining TTT test is a revisit-supervised bounded adapter, scored on the next untouched view. The alternative is a trained fast-weight read, which needs held-out floors and dates.

### Operator 3: loop closure

Loop measurement:
- The first factor is LingBot depth plus an RGB matcher plus PnP. On OQ01 36->300 it gives 0.022 m / 0.08 deg and stays within 1.4 cm of GT in every ring case.
- Blind joint LingBot 4+4 relocalization is not stable: on E1 the rotation error goes from 28 to 87 deg.
- Passive attention reads of evicted KV hurt (S2-0) or help only weakly (S2-2: median 1%, oracle about 5%).

Loop correction:
- Use a keyframe PGO with D2 marginal covariances plus the loop edge, then rigidly re-anchor the live window.
- Putting the loop factor inside the fixed lag diverges: 64r reached 59 m and 4r 287 m (S3-1).

| Rings | Corrected-map ATE, D2 -> PGO (m) | Change |
|---|---|---|
| 64r | 0.656 -> 0.146 | -78% |
| 16r | 0.591 -> 0.135 | -77% |
| 8r | 0.354 -> 0.108 | -69% |
| 4r | 1.04 -> 0.449 | -57% |
| 0r | 3.389 -> 3.457 | +2% |

Status: HOLD under the pre-declared suffix rule, which improved in 3/5 cases. RPE10 rises in every case because a single loop adds local distortion. The odometry covariances are consistent (chi2/6 <= 0.74 at 64/16/8/4r), so S3-3 rejected the over-tight-covariance hypothesis. At 0r (chi2/6 = 3.2), suspect scale drift; Sim(3) is a candidate fix and is untested.

### Proposal source for SLAMFormer-inf

- Retrieval is the argmin over sealed submaps by the fused metric pose.
- Hilti cross-session co-visibility is too poor for any measurement method (PnP succeeded 0/150).

## 3. Blockers and next steps

1. **Data.** OQ01 has one loop event, and Hilti lacks measurable co-visibility. OQ02 was recorded 7 minutes after OQ01 at the same site, in the same TLS GT frame, with LiDAR. It is downloading now.
   - Next: run D2 plus PnP loops plus PGO on OQ01->OQ02 as a multi-loop, held-out evaluation.
   - Freeze all rules before opening OQ02.
2. **Hardware.** The local 4090 hung twice and needs a reboot. Use Torch (alantorch) for GPU work until then.
3. **Operator 1 gaps.** Two items stay open: the cause of the 75x kinematic inflation, and the dense-ring gap to FAST-LIO2.

## 4. Run index

| Topic | Runs |
|---|---|
| Stage 1 diagnostics | `runs/stage1-diag-20261128`, `runs/stage1-diag2-20261128` (rounds 1-3) |
| Memory and TTT | `runs/stage2-s20-torch-20261129/attempt3`, `runs/stage2-s21-torch-20261129/out`, `runs/stage2-s22-torch-20261129` |
| Token map | `runs/t0-tokenmap-20261129`, `runs/t1-tokenreadout-20261129` |
| Loop closure | `runs/s30-loopmeas-20261129`, `runs/s31-pnploop-20261129`, `runs/s32-pgo-20261129`, `runs/s33-pgo-helmert-20261129` |
| Dual reviews | `/home/asus/Research/codex_out/codex_*audit*.md` |

## 5. OQ02 held-out result (pre-registered, sha deb461f9...; runs/oq02-heldout-20261129/)

### P1: PASS
D2 was frozen and generalises to a held-out LiDAR route.

| Rings | D2 live ATE (m) | FAST-LIO2 (m) |
|---|---|---|
| 8r | 0.174 | 13.20 |
| 4r | 0.304 | 12.78 |
| 64r | 0.669 | 0.057 |
| 16r | 0.503 | 0.058 |

### P2: HOLD
- The loop verification was badly designed by the Lead.
- The chi2 test estimated pixel variance from the same inlier residuals it then tested, so chi2 equals its dof and the test accepts everything.
- Result: 13/175 false accepts, and the corrected map got worse at 64/16/8/4r.
- The principled replacement is an evidence test against the new-place hypothesis, not a self-normalised residual test. Two candidates:
  - (a) full-ray mixture likelihood of the candidate's LiDAR rays on the old submap's LIN-SLAM field versus "new place" (blueprint Operator 3);
  - (b) PnP variance from inliers, with the statistic computed on withheld matches.
- OQ02 is now opened, so any fix must be validated on a further unseen route (keble / blenheim / christ-church multi-session). Re-scoring OQ02 would be test-set reuse.

## 6. S3-4 dev verification (runs/s34-verify-dev-20261129/, dev = OQ01 + OQ02)

Ruling: HOLD.

### V1: full-ray log Bayes factor (BF) vs new place
- It accepts 0/10 false edges.
- It accepts only 13/134 true edges.
- The ranking separates the two classes strongly: median log BF is -9.6k nats for true edges and -41k nats for false edges.
- The absolute calibration is wrong. Even true edges sit far below 0.

### V2: withheld-match chi2
- It accepts 80/167 true edges.
- It also accepts 5/13 false edges.

### Unifying diagnosis (Lead hypothesis, to dual-review)
The independent-ray LiDAR likelihood over-counts evidence. Correlated per-spin errors (map discretisation, pose and deskew errors) are treated as independent. The same flaw explains three symptoms:
1. Operator 1's 75x IMU kinematic inflation. The aggregate LiDAR evidence is overconfident, so the IMU absorbs the disagreement.
2. The 64r divergence when rays are increased (D4-a).
3. The absolute miscalibration of V1 (log BF in the -10^4 nats range).

### Next core item: a correlated LiDAR likelihood
Candidate mechanisms:
- an effective-sample-size or variance-component model of within-spin correlation, estimated online;
- a per-cell aggregated likelihood, as Bug C attempted;
- explicit pose-uncertainty marginalisation in V1.

Each must be single-variable and dual-reviewed. Validate on dev, then test once on an unseen route.
