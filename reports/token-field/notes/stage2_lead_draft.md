# Stage 2 Lead Draft (Claude Code, 2026-11-28) — Operator 2/3 after Phase-1 & Stage-1 evidence

## 0. Verified facts this draft rests on
F1. LingBot-Map 2.0 streaming memory (token_field/stage0_lingbot_v2/sdpa_stream.py:27-52,119-121): every global layer keeps patch KV only for anchors [0,A) and a 64-frame window; patch KV of older frames is EVICTED; 5 special tokens/frame are kept for all frames. So any revisit older than 64 frames (OQ01 36->300; any cross-session revisit) cannot attend to the old place's patch tokens.
F2. Phase-1 TTT (scratchpad p1/token_field/ttt.py:120-170, field.py:118-140) is a per-cell damped GN on 64-d cell tokens with a compact local kernel and a LINEAR descriptor head. With block-diagonal H per cell, one step = ridge-regularised kernel mean of observed descriptors shrunk to z0. I.e. that TTT is mathematically explicit voxel-mean writing with forgetting; the Phase-1 "TTT == descriptor sidecar" NO-GO was structurally forced, not evidence against TTT in general.
F3. Operator 1 (D2 VCE) now runs metric LiDAR+IMU+LingBot without GT, 0.35-1.04 m on OQ01 (8r/4r beat FAST-LIO2). Diagnostics D3-D6 (vision contribution, ray budget, grid, IMU time offset) are running.
F4. NEW DATA: Hilti 2026 per-floor GT is in a common floor-plan frame across sessions (verified: floor_6 4 sessions 2025-06-18..12-02, 45-64% of trajectory within 1 m of another session; floor_UG1 6 sessions; floor_2 5 sessions). GT files: /home/asus/datasets/hilti_trimble_2026/groundtruth_all/. floor_6 rosbags being downloaded (06-18, 12-02 r1, 12-02 r2; 07-07 r1 already extracted). No LiDAR in Hilti (cam0/cam1 fisheye + 1 kHz IMU). Real construction-progress appearance change.
F5. Local RTX 4090 48 GB idle. LingBot v2 weights currently at alantorch:/scratch/yz11502/Research/weights/lingbot-map-v2/model_weights.pt.

## 1. Thesis (one sentence)
Explicit memory is the zero-compression limit of test-time training; TTT earns its place exactly where memory is byte-bounded and must answer queries from viewpoints/sessions never stored. The place to test that is LingBot v2's evicted patch KV, i.e. SLAMFormer-inf-style bounded memory, not a per-cell linear field.

## 2. Architecture (one primitive, every memory is a linear-in-parameters field solved in closed form)
S_k = (A_k in SE(3), z_k, M_k)
- z_k : LIN-SLAM-style metric scalar field (Operator 1, exists). Its MAP solve is already "TTT with exact closed form" over a spatial basis.
- M_k : per-submap attention memory for LingBot v2 global layers 12..23 (revisable layers; SLAMFormer-inf PGGO reopens exactly these). M_k = per layer/head a set of m slots (K_m, b_m, V_m), b_m = log mass. Read as one extra partial-softmax branch merged EXACTLY with the live window by log-sum-exp (flash-attention partial-state merge), so the backbone stays frozen and untrained.
- Write (Operator 2) when frames leave the window, assigned to submap k:
  * explicit step-0: K_m,V_m = mass-weighted k-means centroids of evicted keys/values, b_m = log count (token merging). This IS the explicit baseline.
  * TTT step: keep K_m,b_m; solve V_m in closed form = argmin over self-queries Q (the evicted frames' own queries, causal) of || softmax(Q K_m^T + b) V_m - O_evicted(Q) ||^2 + ridge, where O_evicted is the exact partial attention output over the evicted tokens. Ridge weight from evidence/GCV (no LR, no step count). Byte-identical to step-0 by construction; step-0 is nested => single-variable comparison.
  * revisit consolidation: when later frames attend M_k, add their (q, exact-partial-output) pairs only when the raw KV is still in-window (no oracle), re-solve.
- Operator 3: SLAMFormer-inf PGGO over {M_k} on layers 12..23 proposes wide-basin loops; full-ray / photometric mixture vs "new place" verifies; A_k moves rigidly. (Unchanged from blueprint; not tested tonight.)

## 3. Staged falsification (pre-declared, no tuning)
S2-0 (memory-relevance gate, frozen LingBot v2, A=8 native): arms = native-drop vs FULL-KV oracle (never evict). Sets: OQ01 frames 290-352 (revisit of 30-45), Hilti floor_6 cross-session (stream session A then session B, score B in A's frame via shared floor GT, Sim3 fitted on A only). Metric: rigid ATE of revisit frames, RPE10, plus per-layer attention output. Go if oracle reduces revisit-segment ATE by >=20% vs drop on >=1 of 2 sets; else the memory route is moot for LingBot v2 and Stage 2 must move to Operator 3 (explicit PGGO loop) instead.
S2-1 (TTT vs explicit at equal bytes): budgets m = P/8 and P/32 slots per evicted frame-equivalent. Arms: drop, uniform-subsample KV, k-means merge (explicit), closed-form-V TTT (nested on merge), oracle. Metric: fraction of oracle gap closed on revisit queries (layer-output error AND revisit ATE). Pre-declared: TTT must close >=25% more of the oracle gap than k-means merge at equal bytes on >=2 of 3 revisit sets (OQ01 loop, Hilti f6 A->B, Hilti f6 A->B->C), else KILL TTT memory and keep explicit merge.
S2-2 only after S2-1 GO: key refinement / learned preconditioner (meta-learned) and PGGO.

## 4. Assumptions to audit
A1. LSE merge of a memory branch with the live window reproduces exact attention when memory = full evicted KV (oracle) — must be bitwise-close to never-evict run.
A2. Self-queries of evicted frames are an adequate TTT target distribution for future revisit queries (the generalisation question itself — this is what S2-1 measures).
A3. Hilti fisheye: Stage 0 already ran hilti_f6_run1 through LingBot v2 (runs/stage0-lingbot-v2-h200/artifacts/hilti_f6_run1_A8.npz) — reuse that preprocessing for other sessions.
A4. Memory/compute: full-KV oracle for ~600-1000 frames x 24 layers at bf16 fits a 48 GB 4090 only if restricted to layers 12..23 and frames subsampled; else H200.
A5. Scoring cross-session in a common frame: Sim3/SE3 fitted on session A frames only, applied to B (no B GT used in alignment).
