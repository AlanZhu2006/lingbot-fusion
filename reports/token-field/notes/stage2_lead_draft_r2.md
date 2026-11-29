# Stage 2 Lead Draft r2 (Claude Code, 2026-11-29) — after S2-0/S2-1/S2-2

## Evidence (all verified, single-stack Torch runs)
E1 S2-0: passive read of all evicted LingBot v2 patch KV hurts local closure (OQ01 36->300 0.43 -> 1.18-1.24 m); retired pages take 40-70% attention mass, true place 3-6% (mass ~ page count).
E2 S2-1: closed-form residual-V TTT loses to explicit k-means merge at equal bytes (OQ01 gap-closed 0.02/-0.28; Hilti +1.1/+1.6 m). TTT (inference-time, no trained read) closed as negative.
E3 S2-2 (runs/stage2-s22-torch-20261129/s22_summary.md): explicit merged place memory: 5/6 wins but median RMSE reduction 1.0% (fail); even ORACLE place 6/6 wins, median ~5%. Base D RGB-only cross-session RMSE is 5.5-16 m with RPE10 rotation 23-77 deg. Memory effects (1-5%) are tiny versus the base failure.
E4 Operator 1 (D2 VCE, LiDAR+IMU+LingBot) is metric: OQ01 0.35-1.04 m, Hilti 0r+IMU 0.62-0.97 m. Vision adds 5-12% at 64/16/4r (D3).

## Diagnosis
Frozen LingBot v2 cannot exploit memory passively through attention, even at the right place. Cross-session error is dominated by the base (no metric, no IMU, drift); passive memory cannot correct it. Loop closure must be an explicit relative-pose measurement plus graph correction, not an attention side effect.

## Proposed redesign of Operator 2/3 (mainline: LingBot v2 + SLAMFormer-inf + LIN-SLAM; TTT deferred to a trained variant)
- Memory M_k = explicit compact submap record: keyframe images or patch tokens (merged KV is already shown cheap), metric z_k surface, anchor A_k.
- Retrieval: metric pose from Operator 1 (k nearest by fused pose; no learned descriptor, no threshold — argmin over sealed submaps, as in S2-1), optionally confirmed by full-ray / photometric likelihood vs new-place (blueprint Operator 3).
- Relocalization measurement: a JOINT LingBot v2 forward pass on [retrieved submap keyframes | current frame window] (a short bidirectional clip), giving the relative pose T_{k,t} and its scale-free uncertainty. This is how feed-forward 3D foundation models are designed to be used: multi-view joint inference, not streaming memory reads.
- Correction: insert T_{k,t} as a loop factor (scale from Operator 1's metric gauge, robust Student-t like other factors, weight via VCE group "loop") in Operator 1's fixed-lag graph, plus a SLAMFormer-inf-style PGGO / anchor update on A_k for the out-of-lag history.
- TTT is re-scoped: only a TRAINED fast-weight read (LaCT/TTT3R-style), trained on Hilti's 30 multi-session sequences, can be revisited later; not now.

## Cheapest falsification (S3-0, <= 1 GPU-hour)
On Hilti floor_6 events E1-E4 and OQ01 36->300: for each scored B frame t (or every 10th), retrieve submap k by GT-free fused pose (Operator 1 Hilti run exists only for July run1 -> for the probe use LingBot D pose + A-only alignment as the key, and ORACLE retrieval as privileged upper bound), run one joint LingBot pass on [8 keyframes of k | t-3..t], read relative pose; measure relocalization error vs GT relative pose (median translation/rotation, success rate within 0.5 m / 5 deg). Compare to the drifted D relative pose. Pre-declared: joint-pass relocalization must reduce median relative-pose error vs D by >= 50% on >= 4/5 events for the redesign to proceed to graph integration.

## Assumptions to audit
A1 LingBot v2 causal checkpoint supports a short bidirectional clip (scale_frames=8 init is bidirectional) with arbitrary frame order (retrieved keyframes first, then current).
A2 Relative pose between clip frames is scale-ambiguous; ratio-only metrics or Operator-1 scale needed.
A3 Hilti viewpoint overlap: July->Dec r2 had only 5/3734 co-facing frames — events with little co-visibility should show failures; report per-event co-visibility.
