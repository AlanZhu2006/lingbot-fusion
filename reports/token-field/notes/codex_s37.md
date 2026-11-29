**The dev diagnostics support both mechanisms.** The fixed OQ01 prior imports trajectory error into the OQ02 map. Re-anchoring introduces live trajectory jumps, and localized deformation remains in the retrospective map. The as-is replay reproduced every S3-6 OQ02 anchor and both saved trajectories exactly.

### D-imp · OQ02 corrected map

Each cell gives **dev ATE (m) / translation RPE10 (m) / rotation RPE10 (°)**. The privileged diagnostic substituted OQ01 GT geometry while still estimating inter-session alignment from the frozen loops. Joint-free fixed the first OQ01 node and optimized both sessions with their D2 odometry.

| Rings | S3-6 as-is | GT OQ01 prior **(privileged)** | Joint-free | Within-OQ02 only |
|---:|---|---|---|---|
| 64 | .687 / .088 / .69 | .087 / .078 / .62 | .147 / .084 / .64 | .167 / .087 / .62 |
| 16 | .637 / .096 / .74 | .076 / .087 / .67 | .167 / .091 / .68 | .121 / .090 / .64 |
| 8 | .348 / .161 / .78 | .070 / .084 / .71 | .171 / .076 / .60 | .195 / .076 / .62 |
| 4 | 1.084 / .126 / .91 | .100 / .105 / .73 | .309 / .122 / .84 | .295 / .120 / .85 |
| 0 | 6.880 / 2.296 / 2.52 | 6.880 / 2.296 / 2.52 | 6.880 / 2.296 / 2.52 | 6.880 / 2.296 / 2.52 |

All three interventions lowered ATE at every LiDAR setting. The privileged substitution produced the largest reduction in every case. [Dev ablation results, including D2 controls](/home/asus/Research/revisit-geometry/runs/s37-pgo-diag-dev-20261129/dev_error_import.csv)

### D-jump · S3-6 trajectories

RPE10 entries give **all pairs → pairs crossing no re-anchor**, in m/°. The jump is the camera displacement at the same timestamp under the old and new anchors. Max/mean measures final per-edge translation deformation against D2 odometry.

| Dev route | Rings | Non-crossing / all pairs | Max jump (m) | Live RPE10 | Corrected-map RPE10 | Edge max/mean |
|---|---:|---:|---:|---|---|---:|
| OQ02 | 64 | 59/341 | 1.134 | .267/.82 → .109/.69 | .088/.69 → .106/.71 | 7.5 |
| OQ02 | 16 | 49/341 | 1.139 | .252/.88 → .123/.78 | .096/.74 → .120/.80 | 6.3 |
| OQ02 | 8 | 49/341 | .322 | .166/.80 → .075/.61 | .161/.78 → .142/.93 | 232.1 |
| OQ02 | 4 | 39/341 | 1.207 | .301/1.14 → .102/.79 | .126/.91 → .096/.81 | 38.5 |
| OQ01 | 64 | 332/342 | 1.542 | .257/.55 → .079/.53 | .079/.54 → .079/.53 | 4.0 |
| OQ01 | 16 | 332/342 | 1.397 | .235/.57 → .076/.55 | .075/.56 → .076/.55 | 3.6 |
| OQ01 | 8 | 332/342 | .921 | .166/.57 → .080/.57 | .080/.57 → .080/.57 | 4.2 |
| OQ01 | 4 | 332/342 | 1.950 | .351/.97 → .113/.82 | .111/.80 → .113/.81 | 5.4 |

Every non-crossing live pair matched the corresponding D2 live relative pose. Corrected-map translation RPE10 still exceeded the D2 **lagged-map** value on those same OQ02 pairs at every LiDAR setting. S3-6 builds its graph from published live odometry, so that distinction matters.

**The clearest localized failure was OQ02 8r, edge 12→13.** It absorbed 0.794 m of deformation. The 10 pairs crossing it contributed 67.6% of total map translation squared RPE10. Its covariance eigenvalue spread was 2.44, below the route median of 2.95, while its Student weight fell to 0.00058. This supports robust downweighting at that edge. Across OQ02 solves, the median share of incremental translation deformation within five frames of the arriving loop endpoints was 23–28%, over about 5% of eligible edges.

[All 128 event jumps and published steps](/home/asus/Research/revisit-geometry/runs/s37-pgo-diag-dev-20261129/dev_reanchor_events.csv) · [Per-edge deformation and covariance](/home/asus/Research/revisit-geometry/runs/s37-pgo-diag-dev-20261129/dev_final_map_edges.csv) · [Per-solve edge increments](/home/asus/Research/revisit-geometry/runs/s37-pgo-diag-dev-20261129/dev_event_map_edge_increments.csv) · [Full dev diagnosis](/home/asus/Research/revisit-geometry/runs/s37-pgo-diag-dev-20261129/dev_diagnosis.md)