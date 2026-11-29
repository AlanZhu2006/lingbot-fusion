**S3-2 decision: hold integration.** PGO re-anchoring reduced corrected-map suffix RMSE in **3/5** ring cases, below the required 4/5. All five passed the whole-route corrected-map ATE guard.

| Rings | Map suffix RMSE, D2 → PGO (m) | Whole-route map ATE, D2 → PGO (m) | Live ATE change |
|---:|---:|---:|---:|
| 64 | 0.962 → 0.715 | 0.656 → 0.146 | −8.2% |
| 16 | 0.827 → 0.653 | 0.591 → 0.135 | −6.7% |
| 8 | 0.545 → 0.437 | 0.354 → 0.108 | −7.1% |
| 4 | 0.970 → 1.497 | 1.041 → 0.449 | +6.5% |
| 0 | 3.128 → 4.567 | 3.389 → 3.457 | +6.3% |

At **4r**, PGO closed the 36→300 pair to **7.9 mm** and cut whole-route map ATE by 57%, yet suffix RMSE rose by 0.527 m. Rigid re-anchoring preserved every subsequent D2 relative motion to numerical precision. The large S3-1 live divergence did not recur.

Each case used one graph solve at frame 300. Odometry covariances came from D2’s full publication-time window marginal, retaining adjacent-camera cross-covariance and treating separate edges as independent. Active velocities and gravity rotated with the window, and biases remained bitwise identical.

The CPU-only A1/8r control matched all 17 archived arrays and the full VCE log. All 1,024 protected entries and 48 output checksums verified. **Single-event evidence.**

[Full metrics, closure errors and RPE10](/home/asus/Research/revisit-geometry/runs/s32-pgo-20261129/s32_summary.md) · [JSON report](/home/asus/Research/revisit-geometry/runs/s32-pgo-20261129/s32_report.json) · [Checksums](/home/asus/Research/revisit-geometry/runs/s32-pgo-20261129/outputs.sha256)