**S3-1 decision: hold mainline integration.** The PnP factor reduced live suffix RMSE in **2/5** ring cases. Whole-route live ATE exceeded the 5% guard at 64r, 4r and 0r. The corrected-map suffix also improved in **2/5** cases.

| Rings | Live suffix RMSE, D2 → D2+loop | Whole-route live ATE change |
|---:|---:|---:|
| 64 | 0.960 → 59.726 m | +3,512% |
| 16 | 0.826 → 0.524 m | −7.67% |
| 8 | 0.544 → 0.466 m | −4.21% |
| 4 | 0.968 → 286.944 m | +10,904% |
| 0 | 2.897 → 4.892 m | +8.66% |

Each replay inserted one factor at frame 300 against frame 36’s map pose, frozen at frame 44. I used A1 depth and each ring case’s own causal frame-36 scale. All five PnP solves had 134 inliers. At 64r and 4r, the measured edge was within **1.4 cm** of GT in both cases. The large trajectory errors developed after insertion.

All cases used the inlier-derived GN covariance at insertion. Four had sufficient redundancy for a fifth VCE group on subsequent solves. The 0r case retained the original covariance.

The CPU-only A1/8r control matched all 17 archived arrays and the VCE log bitwise. All 978 protected entries and 39 output checksums verified. **This is single-event evidence.**

[Full live and corrected-map metrics](/home/asus/Research/revisit-geometry/runs/s31-pnploop-20261129/s31_summary.md) · [JSON report](/home/asus/Research/revisit-geometry/runs/s31-pnploop-20261129/s31_report.json) · [Checksums](/home/asus/Research/revisit-geometry/runs/s31-pnploop-20261129/outputs.sha256)