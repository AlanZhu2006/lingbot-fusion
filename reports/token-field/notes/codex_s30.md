**S3-0 decision: hold one-anchor replay.** Blind 4+4 improved both primary measures on E3, but E1 median rotation worsened by 58.42°. The oracle also lost rotation on E1.

| Event | Median rotation, D → joint | Median normalized translation, D → joint | Joint failures |
|---|---:|---:|---:|
| E1 Jun→Jul | 28.16° → 86.58° | 1.864 → 1.476 | 0/22 |
| E3 Dec1→Dec2 | 20.46° → 12.66° | 0.852 → 0.666 | 0/38 |

Fixed PnP reproduced OQ01 at **0.02184 m / 0.07972°**, with 129 inliers. It returned **0/150** blind Hilti grid measurements. The descriptive 50% tally was **0/5 blind** and **1/5 oracle/fixed**.

**Cold-stream diagnosis is partial.** The 4090 stopped responding during July after all 377 distinct measurement clips and 55 old-depth records were saved. Archived, identical-image cold prefixes supplied July and Dec1. The Dec2 cold comparison shared by E3 and E4 remains unavailable. I signalled the probe at 5.50 minutes. GPU release remained unverified, and no reset was issued.

Verified all 453 output checksums. [Summary](/home/asus/Research/revisit-geometry/runs/s30-loopmeas-20261129/s30_summary.md) · [JSON report](/home/asus/Research/revisit-geometry/runs/s30-loopmeas-20261129/s30_report.json) · [Checksums](/home/asus/Research/revisit-geometry/runs/s30-loopmeas-20261129/outputs.sha256)