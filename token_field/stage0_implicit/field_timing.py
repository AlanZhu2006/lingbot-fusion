"""Paired field-only timer on the same OQ01 ray stream and poses."""
import json
import time

import numpy as np

from ._scalar_field_reference import SharedScalarField as Reference
from .full_route import OUT, OQ01SpinReader, SharedScalarField


def run():
    r = OQ01SpinReader()
    poses = np.load(OUT/'diagnostics/s500_500_64r_archived.npz')['T_world_lidar']
    stats = {}
    try:
        for name, cls in [('reference', Reference), ('block_hash', SharedScalarField)]:
            field = cls()
            durations = []
            for index, pose in enumerate(poses[:150]):
                sp = r.read_spin(500 + index)
                q = sp['pts']
                dest = q @ pose[:3, :3].T + pose[:3, 3]
                orig = np.broadcast_to(pose[:3, 3], dest.shape)
                directions = (dest-orig) / sp['range'][:, None]
                first = time.perf_counter()
                field.eval_value_and_grad(dest[::32])
                field.integrate_rays(orig, directions, sp['range'], max_rays=2500)
                durations.append(time.perf_counter()-first)
            stats[name] = dict(ms_per_spin=1000*np.mean(durations), vertices=field.num_vertices)
        assert stats['reference']['vertices'] == stats['block_hash']['vertices']
        stats['speedup'] = stats['reference']['ms_per_spin']/stats['block_hash']['ms_per_spin']
        stats['spins'] = 150
        (OUT/'field_timing.json').write_text(json.dumps(stats,indent=2))
    finally:
        r.close()


if __name__ == '__main__':
    run()
