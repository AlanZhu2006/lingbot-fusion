**Operator 3 v2 (A2) failed the preregistered dev check.** On OQ02, A2 improved map ATE over D2 in **4/4** LiDAR settings and accepted **zero false edges**. Map translational RPE10 rose **59.14%, 83.70%, 31.35% and 13.52%** at 64/16/8/4 rings. All four exceeded the 10% limit, so the ruling does not license an unseen-route test.

Each cell below gives **dev ATE (m) / all-pair translation RPE10 (m) / rotation RPE10 (°)**. T/F counts are shared by A0, A1 and A2. All three arms published the exact D2 live poses, with corrections carried by the map-from-odometry transform.

| Route | Rings | Accepted T/F | Live odometry | D2 lagged map | A0 map | A1 map | A2 map |
|---|---:|---:|---|---|---|---|---|
| OQ02 | 64 | 30/0 | .669/.082/.59 | .670/.054/.44 | .687/.088/.69 | .147/.084/.64 | .153/.087/.64 |
| OQ02 | 16 | 31/0 | .503/.088/.62 | .503/.051/.43 | .637/.096/.74 | .167/.091/.68 | .172/.094/.70 |
| OQ02 | 8 | 31/0 | .174/.075/.61 | .174/.060/.48 | .348/.161/.78 | .171/.076/.60 | .167/.079/.64 |
| OQ02 | 4 | 32/0 | .304/.120/.83 | .303/.108/.76 | 1.084/.126/.91 | .309/.122/.84 | .300/.123/.87 |
| OQ01 | 64 | 1/0 | .655/.079/.54 | .656/.049/.42 | .147/.079/.54 | .147/.079/.54 | .147/.079/.54 |
| OQ01 | 16 | 1/0 | .590/.076/.56 | .591/.048/.41 | .135/.075/.56 | .135/.075/.56 | .135/.075/.56 |
| OQ01 | 8 | 1/0 | .354/.080/.57 | .354/.054/.40 | .108/.080/.57 | .108/.080/.57 | .108/.080/.57 |
| OQ01 | 4 | 1/0 | 1.040/.112/.81 | 1.041/.100/.74 | .449/.111/.80 | .449/.111/.80 | .450/.111/.80 |

| Route | Rings | A2 quarter RMSEs (m) | Translation edge max/mean, A0 → A1 → A2 | A2 rotation max/mean |
|---|---:|---|---|---:|
| OQ02 | 64 | .134 / .132 / .131 / .201 | 7.48 → 15.34 → 9.90 | 5.44 |
| OQ02 | 16 | .152 / .138 / .133 / .241 | 6.32 → 9.74 → 12.18 | 5.04 |
| OQ02 | 8 | .168 / .087 / .182 / .206 | 232.06 → 57.44 → 7.81 | 5.21 |
| OQ02 | 4 | .271 / .300 / .198 / .391 | 38.45 → 5.34 → 4.61 | 3.80 |
| OQ01 | 64 | .167 / .118 / .136 / .159 | 3.95 → 3.95 → 3.95 | 6.05 |
| OQ01 | 16 | .151 / .124 / .127 / .134 | 3.60 → 3.60 → 3.61 | 6.02 |
| OQ01 | 8 | .107 / .082 / .129 / .110 | 4.18 → 4.18 → 4.18 | 5.30 |
| OQ01 | 4 | .287 / .417 / .344 / .657 | 5.43 → 5.43 → 5.43 | 4.68 |

A0 reproduced S3-6, and A1 reproduced S3-7 joint-free in the archived chart. On OQ02 8r, joint optimization reduced the peak edge deformation from **0.794 m to 0.041 m**. Gaussian odometry reduced it further to **0.008 m**, while map translational RPE10 increased from **0.0763 m to 0.0789 m**. Removing the concentrated deformation did not resolve the route-level RPE10 failure.

A2 was frozen before scoring under SHA-256 `e443b1074d62bb181a0d0e06b24c5dbf1ba41cfd0c7026a86c99c1e8e07a5122`. A post-freeze array-shape fix allowed the independent objective check to complete. All 24 sealed prediction streams verified. [Freeze manifest](/home/asus/Research/revisit-geometry/runs/s38-pgo-v2-dev-20261129/operator3_v2_a2.sha256) · [Full per-arm quarters and deformation](/home/asus/Research/revisit-geometry/runs/s38-pgo-v2-dev-20261129/dev_report.md) · [Machine-readable metrics](/home/asus/Research/revisit-geometry/runs/s38-pgo-v2-dev-20261129/dev_metrics.csv) · [Evaluator note](/home/asus/Research/revisit-geometry/runs/s38-pgo-v2-dev-20261129/dev_evaluator_note.md)