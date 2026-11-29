"""Run the 20-spin parity test and reproduce Stage 0 probes 0 through 2."""
import json

from .full_route import OUT
from .run_probes import (OQ01SpinReader, load_oq01_gt_lidar, probe0_synthetic_geometry,
                         probe1_oq01_surface, probe2_false_loop_killer)
from .score_route import delta
from .test_scalar_field import real_spin_parity


def main():
    result = dict(parity=real_spin_parity())
    r = OQ01SpinReader()
    try:
        t, poses = load_oq01_gt_lidar()
        result.update(probe0_synthetic=probe0_synthetic_geometry(),
                      probe1_surface=probe1_oq01_surface(r,t,poses),
                      probe2_false_loop=probe2_false_loop_killer(r,t,poses))
    finally:
        r.close()
    archived = json.loads((OUT/'report.json').read_text())
    assert max(delta(result[k], archived[k]) for k in result if k in archived) < 1e-10
    assert result['probe2_false_loop']['zero_threshold_100pct_separation']
    (OUT/'field_verification.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__ == '__main__':
    main()
