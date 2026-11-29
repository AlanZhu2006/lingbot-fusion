# Token-level Neural Implicit Map — Lead Draft (Claude Code, 2026-11-29)

User's intended mainline (restated): use LingBot v2 TOKENS as the content of a LIN/PIN-SLAM-style neural implicit map, and run SLAMFormer-inf (loop proposal + PGGO) and TTT on that token map.

## Gap vs what has been run
- Operator 1 field z_k (token_field/stage0_implicit/scalar_field.py) = 1 scalar per vertex, fixed basis; LingBot enters only as pose factors (+depth rows). Not token-level.
- S2-0/1/2 used LingBot KV pages as ATTENTION memory for the frozen backbone (token-level, but not a 3D-queryable implicit map). Negative for passive reads (S2-0), TTT<merge (S2-1), merge gain not replicated, base RGB drift 5.5-16 m (S2-2).
- Phase 1 token_field/field.py SubmapTokenField = metric lattice of 64-d tokens with a learned decoder (SDF/descriptor/RGB) and TTT write — the right SHAPE, but tokens were not LingBot tokens.

## Proposed unified primitive
S_k = (A_k in SE(3), {(c_i, tau_i)}) : sparse metric lattice (chart-local) whose cell tokens tau_i are LIFTED LingBot v2 patch tokens.
- Write / init (explicit, step 0): each frame's patch tokens (layer L, d=1024 -> fixed projection) are lifted to 3D using LingBot depth scaled by Operator 1's metric gauge eta and Operator 1 poses; voxel-mean pooled into cells.
- Decoder: F(y) = g(interp tau(y), local offset) -> signed distance / first-return range; descriptor head for place matching.
- TTT = the LIN/PIN-SLAM online map optimisation itself: tokens (and only tokens) are updated by the SAME first-return ray likelihood + VCE-weighted visual-depth likelihood Operator 1 already uses. TTT is native here, not bolted on; equal-bytes comparator = frozen voxel-mean tokens (explicit).
- Tracking: Operator 1 registers rays against F instead of the scalar field (same likelihood).
- SLAMFormer-inf: loop proposal = attention between current-frame LingBot tokens and submap tokens (same token space, no separate descriptor model); PGGO moves anchors A_k; verification = full-ray mixture likelihood on F vs new-place.

## Staged falsification
T0 (no training, <=1 day, OQ01 + local 4090 now healthy): does the foundation GEOMETRY prior fill sparse LiDAR? Metric = M0 held-out 48-ring first-intersection error (token_field/m0/metrics.py) in the 13 locked blocks, using Operator 1 D2 poses. Arms at 8r and 4r: (a) LiDAR-only scalar field (current), (b) LingBot depth lifted at eta (vision-only surface), (c) joint field: LiDAR rays + LingBot depth rows, VCE-weighted (no hand weights). Pre-declared: (c) must beat (a) by >=20% median held-out error at 4r and 8r, and not be worse than (a) at 64r by >5%.
T1 (needs offline decoder training; multi-day GPU; separate dual review): token decoder g trained on held-out-domain LiDAR/RGB data (TartanGround/ARKitScenes as in M1), then token-map vs scalar-field at equal bytes on T0 metric; TTT-on-tokens vs frozen explicit tokens.
T2: loop proposal by token attention on Hilti floor_6 (cross-session) — but first measure co-visibility (Stage 3 audit found 0 SIFT matches for nearest-position cross-session pairs in E1/E2/E4).

## Assumptions to audit
A1 Which LingBot layer/token is best lifted (patch tokens at layer 23 vs DPT features); 576 patches/frame at 512x288.
A2 LingBot depth is up-to-scale per frame; eta from Operator 1 makes it metric — check the archived gauge on OQ01.
A3 M0 held-out metric is compatible with Operator 1 D2 poses (different pose source than M0's).
A4 Byte/compute budget for lifting 352 frames x 576 tokens.
