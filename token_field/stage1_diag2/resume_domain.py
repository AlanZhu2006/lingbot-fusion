"""Assess the fixed field's documented coordinate range on final spin poses."""
import numpy as np


def check(archive):
    from token_field.stage0_implicit.scalar_field import _BIAS
    with np.load(archive) as z:
        R_to_cam = z["camera0_from_initial_chart"][:3,:3]
        t_to_cam = z["camera0_from_initial_chart"][:3,3]
        body = (z["spin_body_R_flat_p"][:,9:]-t_to_cam)@R_to_cam
        end = z["spin_end"]
    h = 0.2
    cell = np.floor(body/h)
    outside = np.flatnonzero(((cell < -_BIAS) | (cell >= _BIAS)).any(axis=1))
    return dict(documented_field_halfwidth_m=_BIAS*h,source="spin origin in original field coordinates",
                max_abs_axis_m=np.abs(body).max(axis=0).tolist(),num_spin_origins_outside=len(outside),
                first_spin_outside=int(outside[0]) if len(outside) else None,
                first_outside_elapsed_s=float(end[outside[0]]-end[0]) if len(outside) else None)
