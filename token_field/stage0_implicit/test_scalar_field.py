"""CPU parity against the original global-sort field on 20 consecutive real spins."""
import numpy as np

from ._scalar_field_reference import SharedScalarField as Reference
from .oq01_io import OQ01SpinReader
from .scalar_field import SharedScalarField


def real_spin_parity():
    reader = OQ01SpinReader()
    # Low cap exercises saturation on the short sequence.
    ref, new = Reference(max_weight=1.), SharedScalarField(max_weight=1.)
    errors = dict(value=0., grad=0., min_weight=0., range=0.)
    hits = 0
    try:
        for i in range(20):
            spin = reader.read_spin(i)
            pts = spin["pts"]
            ranges = spin["range"]
            dirs = pts / ranges[:, None]
            origins = np.zeros_like(pts)
            for field in (ref, new):
                field.integrate_rays(origins, dirs, ranges, max_rays=2500)
            assert new.num_vertices == ref.num_vertices
            a, b = [f.eval_value_and_grad(pts[::7]) for f in (ref, new)]
            np.testing.assert_array_equal(a[2], b[2])
            for key, j in (("value", 0), ("grad", 1), ("min_weight", 3)):
                errors[key] = max(errors[key], float(np.max(abs(a[j] - b[j]))))
            a, b = [f.cast_rays(origins[::128], dirs[::128]) for f in (ref, new)]
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            hits += np.isfinite(a).sum()
            errors["range"] = max(errors["range"], float(np.nanmax(abs(a - b))))
        assert hits > 0 and max(errors.values()) < 1e-10
        return dict(max_abs_diff=errors, finite_crossings=int(hits), spins=20)
    finally:
        reader.close()


def test_real_spin_parity():
    real_spin_parity()
