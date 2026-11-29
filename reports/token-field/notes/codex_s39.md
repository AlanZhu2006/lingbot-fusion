**A3 passed the preregistered dev check.** On OQ02, A3 reduced map ATE in all four LiDAR settings. Its largest translational RPE10 increase was **+0.06%**, against the +10% limit. The frozen verifier accepted **124 true / 0 false** OQ02 edges and **4 true / 0 false** standalone OQ01 edges. This licenses **one test on an unseen route only**.

Each cell below gives dev map **ATE / all-pair translational RPE10**, in metres. The final column compares A3 RPE10 with the D2 lagged map.

| Dev route | Rings | D2 lagged | A0 | A1 | A2 | A3 | Δ RPE10 |
|---|---:|---|---|---|---|---|---:|
| OQ02 | 64 | .6700 / .0544 | .6870 / .0879 | .1466 / .0845 | .1527 / .0865 | **.1492 / .0532** | −2.07% |
| OQ02 | 16 | .5034 / .0511 | .6372 / .0960 | .1670 / .0910 | .1724 / .0939 | **.1288 / .0511** | +0.06% |
| OQ02 | 8 | .1737 / .0601 | .3481 / .1607 | .1707 / .0763 | .1667 / .0789 | **.1533 / .0575** | −4.36% |
| OQ02 | 4 | .3030 / .1082 | 1.0845 / .1263 | .3093 / .1217 | .2996 / .1228 | **.2774 / .1062** | −1.84% |
| OQ01 | 64 | .6555 / .0490 | .1465 / .0787 | .1465 / .0787 | .1465 / .0787 | **.1300 / .0489** | −0.27% |
| OQ01 | 16 | .5907 / .0476 | .1346 / .0754 | .1346 / .0754 | .1346 / .0754 | **.1356 / .0474** | −0.44% |
| OQ01 | 8 | .3539 / .0539 | .1084 / .0802 | .1084 / .0802 | .1084 / .0802 | **.1195 / .0538** | −0.15% |
| OQ01 | 4 | 1.0406 / .0997 | .4495 / .1115 | .4495 / .1115 | .4498 / .1115 | **.4589 / .0991** | −0.53% |

| Dev route | Rings | A3 true / false | A3 quarter RMSE, m | A3 max/mean edge deformation, translation / rotation |
|---|---:|---:|---|---|
| OQ02 | 64 | 30 / 0 | .151 / .147 / .149 / .150 | 3.23 / 4.83 |
| OQ02 | 16 | 31 / 0 | .131 / .129 / .121 / .134 | 3.84 / 4.45 |
| OQ02 | 8 | 31 / 0 | .146 / .089 / .196 / .165 | 4.14 / 6.41 |
| OQ02 | 4 | 32 / 0 | .258 / .294 / .241 / .309 | 4.01 / 3.93 |
| OQ01 | 64 | 1 / 0 | .156 / .097 / .119 / .140 | 5.01 / 3.38 |
| OQ01 | 16 | 1 / 0 | .151 / .114 / .120 / .153 | 4.88 / 3.53 |
| OQ01 | 8 | 1 / 0 | .124 / .091 / .134 / .125 | 5.11 / 3.62 |
| OQ01 | 4 | 1 / 0 | .308 / .412 / .302 / .695 | 4.43 / 3.39 |

**Every accepted dev loop was inserted eight camera frames after live query publication.** OQ02 latency was 5.55–8.05 s, with a 5.90 s median in each ring setting. The OQ01 frame 36→300 loop incurred 5.70 s in every setting. [Per-loop timestamps](/home/asus/Research/revisit-geometry/runs/s39-pgo-v3-dev-20261129/dev_loop_latency.csv)

All eight CPU replays reproduced D2’s live poses, retired poses and retirement clocks exactly. A3 used the joint linearized covariance at the newer endpoint’s retirement, including the cross-covariance between endpoints. The deformation ratios above use those retired edges as the reference. The full tables include live scores, rotational RPE10 and both deformation references for every arm. [Full dev report](/home/asus/Research/revisit-geometry/runs/s39-pgo-v3-dev-20261129/dev_report.md) · [Pre-scoring SHA-256 freeze](/home/asus/Research/revisit-geometry/runs/s39-pgo-v3-dev-20261129/operator3_v3_a3.sha256) · [Verified delivery](/home/asus/Research/revisit-geometry/runs/s39-pgo-v3-dev-20261129/dev_delivery.sha256)