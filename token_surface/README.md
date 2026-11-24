# Causal token surface mapping on Oxford Spires

`replay.py` uses the full FAST-LIO2 frontend estimates and its deskewed sensors from `runs/long-oxford`. Current cam0 RGB features and laser points register directly against historical LingBot geometry. PIN is used only by `score.py` as a reference trajectory. No reference trajectory is passed to mapping, tracking, registration acceptance, retrieval or graph updates.

`registration.py` is the shared map-to-sensor interface for both local tracking and first-return loop verification. A surface is decoded from a past keyframe's actual decoder inputs, stored in its own metric camera coordinates. An archived visual keypoint needs finite depth, while a point-to-plane match also needs a valid normal and nearby confirming range. Each branch propagates its last accepted estimate by the same FAST-LIO2 increment. A robust joint solve proposes a correction. Separate current rays validate it. Poor coverage, degeneracy or inconsistent holdout residuals preserve the propagated estimate. Timing uses synchronized image times and the existing short FAST-LIO2 interpolation for scan-to-shutter alignment.

The no-loop runner fits rank-eight source-token updates against current RGB/range under each TTT arm's estimated poses. It writes new K/V and re-reads the original two-view prefix at the same block input to revise an old anchor. The frozen arm re-reads the same prefix. Map revisions become visible after the frame that produced them. Files in `maps` store four FP16 token levels, historical RGB and historical range support. The normal entry point re-opens and decodes these files before using them for tracking. These are latent maps with an explicit cached surface, not a general 3-D SDF. The model performs native two-view/stream inference and geometric pose conditioning through residuals. The optional multi-view surface reader in `conditional.py` transforms neighbors using the current relative pose, scores native token agreement and sensor support, and re-decodes a view when its relative poses change.

`validate_motion.py` replays the sealed maps on an independent trajectory per arm. A second, earlier physical scan at every camera time can veto a proposed correction. Its scan IDs are disjoint from every slow-backend fit/map scan on the route. The scan witness uses eight azimuth sectors, including directions outside the camera field of view. The diagnostic also injects fixed SE(3) offsets into otherwise unmodified localization queries. All acceptance decisions are TLS-free.

`loop_backend.py` uses the immutable descriptor from each map's first publication to rank historical anchors. The geometry verifier initializes the wide-baseline pose with a disjoint-fit PnP and calls the same `register` function as the local frontend. Verified loop factors move actual historical anchor poses in iSAM2. Later local and loop queries read those graph-corrected anchors. Only already arrived map versions are queried. Each map bank is the one built by its corresponding no-loop writer. The validation and graph replays re-estimate all poses online with that bank. Their write gradients are not recomputed on graph-adjusted trajectories.

Training uses the existing five MP3D training buildings and two disjoint validation buildings. Held-out MP3D and HM3D buildings assess depth and a one-step pose diagnostic. The learned 133-parameter view reader and uniform geometric readout are independently replayed on Oxford with no Oxford training.

At a verified return, `revisit.py` compares four interventions on a common place and graph-estimated pose. Frozen re-reading, shared or spatial pre-QKV token updates, and DPT-only adaptation re-decode both the older anchor and the newly arrived map. Subsequent local registration and graph updates consume these new versions. Within each replay, either the frozen or the spatial map supplies the reference branch and chooses candidate opportunities. Each arm estimates and verifies its own factor on subsequent opportunities. The separate known overlapping image pair exercises the write interface even if the autonomous verifier rejects all loops. `write_conditions.py` measures the spatial variation of pre-write sensor residuals at every rolling-window update.

## Reproduce

For the existing sealed results, use the [handoff runbook](../docs/RUNBOOK.md) to verify or rescore them. The following commands create a **new** replay under the project. Keep the value of `base` to resume the same run.

Run from the project root on work-pc. `history_write/run_cpu.sh` supplies the existing CPU-only LingBot runtime. The graph runner also uses the existing NumPy 1.x runtime for the installed GTSAM extension. A complete map-generation window is checkpointed atomically. Rerun the exact command to resume an interrupted route. Completed outputs are protected and partial attempt files remain available. Ground-truth scoring is a separate entry point.

```sh
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
py=/home/asus/miniconda3/envs/lingbot-map/bin/python
base=$(mktemp -d "$PWD/runs/token-surface-replay.XXXXXX")
out="$base/results"
printf 'Replay directory: %s\n' "$base"
"$py" token_surface/check_geometry.py
bash history_write/run_cpu.sh token_surface/replay.py "$base/coverage-check" --limit 8
"$py" token_surface/score.py "$base/coverage-check" "$base/coverage-check-score"
HISTORY_MEMORY=34g bash history_write/run_cpu.sh token_surface/replay.py "$base/route"
bash history_write/run_cpu.sh token_surface/validate_motion.py "$base/route" "$base/witness"
bash history_write/run_cpu.sh token_surface/loop_backend.py "$base/route" "$base/graph"
bash history_write/run_cpu.sh token_surface/train_reader.py "$base/conditional-training"
bash history_write/run_cpu.sh token_surface/loop_backend.py "$base/route" "$base/conditioned" --reader "$base/conditional-training/reader.pt"
bash history_write/run_cpu.sh token_surface/revisit.py "$base/route" "$base/return-pair" --pair 36 217
bash history_write/run_cpu.sh token_surface/revisit.py "$base/route" "$base/return-pair" --read-pair
bash history_write/run_cpu.sh token_surface/revisit.py "$base/route" "$base/return"
bash history_write/run_cpu.sh token_surface/revisit.py "$base/route" "$base/return-local8" --bank local8
bash history_write/run_cpu.sh token_surface/write_conditions.py "$base/route" "$base/spatial-errors.json"
"$py" token_surface/score.py "$base/route" "$out"
"$py" token_surface/report.py "$base" "$out"
```

The archive replayers accept `--follow` to consume only completed map windows as the main run advances. The read histories and physical-scan separation are checked before reporting. Primary results use all synchronized route queries after the initial map exists. Reported CPU processing times exclude the cost of preparing the already available FAST-LIO2 frontend and do not establish onboard real-time operation.
