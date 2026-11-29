**S3-3 ruling: HOLD Operator 3 v1.** H-OD missed its predeclared criterion: **0/5** cases exceeded χ²/6 of 10. Helmert-scaled PGO reduced corrected-map suffix RMSE against D2 in **3/5** cases. All five passed the whole-route corrected-map ATE guard.

| Rings | χ² | χ²/6 | Applied scale | Chain / PnP covariance share | Map suffix RMSE, D2 → Helmert |
|---:|---:|---:|---:|---:|---:|
| 64 | 1.591 | 0.265 | 1 | 99.984% / 0.016% | 0.962 → 0.715 m |
| 16 | 1.237 | 0.206 | 1 | 99.986% / 0.014% | 0.827 → 0.653 m |
| 8 | 0.564 | 0.094 | 1 | 99.985% / 0.015% | 0.545 → 0.437 m |
| 4 | 4.456 | 0.743 | 1 | 99.986% / 0.014% | 0.970 → 1.497 m |
| 0 | 19.048 | 3.175 | 3.175 | 99.980% / 0.020% | 3.128 → 5.524 m |

The four cases at the prescribed floor reproduced S3-2 bitwise. Only 0r changed, and scaling worsened its suffix from **4.567 m** under unscaled S3-2 to **5.524 m**. Corrected-map translational RPE10 also exceeded D2 in every case. All five configurations share one loop event.

The fresh CPU control matched all 17 D2 arrays and the VCE log bitwise. All 1,078 protected entries and 52 output checksums verified.

[Full live and map metrics](</home/asus/Research/revisit-geometry/runs/s33-pgo-helmert-20261129/s33_summary.md>) · [JSON report](</home/asus/Research/revisit-geometry/runs/s33-pgo-helmert-20261129/s33_report.json>) · [Checksums](</home/asus/Research/revisit-geometry/runs/s33-pgo-helmert-20261129/outputs.sha256>)