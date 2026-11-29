# Lead draft: correlated LiDAR likelihood (Claude Code, 2026-11-29)

## Thesis
Operator 1 and the V1 verifier both score each LiDAR firing as an independent first-return observation. The rays within one spin share correlated error sources: field discretisation at h=0.20 m, deskew and pose error, and the extrinsic. The aggregate evidence is therefore over-counted by roughly the ratio N_rays / N_eff.

One flaw explains three observed symptoms:
1. VCE assigns the IMU a kinematic variance of about 75x the datasheet. The IMU absorbs the disagreement with over-confident LiDAR. The white noise density matches the datasheet, D7 shows the IMU code is consistent, and D5 rules out time sync.
2. Raising the ray budget 4x diverges at 64r (D4-a: 43.8 m). Over-counting grows with the ray count.
3. V1 log Bayes factors are around -10^4 nats even for true loops (S3-4), although they rank true above false.

## Candidate mechanisms
All have zero tuned constants and are single-variable.

- M1, cell-aggregated likelihood. Rays hitting the same field cell share one error component, giving covariance per cell = D + 1 1^T s_c. The common-mode variance s_c is a VCE group, estimated online. This is the principled version of the abandoned Bug C (v1). D1-c showed that reverting Bug C alone diverged. Explain why M1 differs.
- M2, effective sample size. Each spin's LiDAR contribution is scaled by N_eff/N. N_eff is estimated from the spatial autocorrelation of whitened residuals (e.g. a variogram over ray angle), not set by hand.
- M3, pose-marginalised V1. Integrate the PnP or registration pose uncertainty in the BF. This is a verifier-only fix.

## Cheapest falsification
On dev only (OQ01 + OQ02), at A1 64/16/8/4r, compare D2 against D2+M1 (or M2):
- (a) Does final s_kin fall by at least 5x?
- (b) Does the 6144-ray 64r case stop diverging?
- (c) Does V1's true-edge acceptance reach at least 50% with 0 false accepts?

Freeze on dev, then test once on an unseen route.

## Assumptions to audit
- A1. The over-counting is within-spin, not across spins.
- A2. D8's failure (per-spin rigid 6-DoF nuisance) was non-identifiability, not evidence against correlation.
- A3. The field cell is the right correlation unit.
