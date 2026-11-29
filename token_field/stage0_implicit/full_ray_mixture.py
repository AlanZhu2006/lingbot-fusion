"""Zero-threshold Exact First-Visible-Return Full-Ray Bayesian Mixture Likelihood (False-Loop Killer)."""

import numpy as np


def full_ray_log_bayes_factor(
    field,
    origins,
    dirs,
    ranges,
    *,
    sigma_rho=0.08,
    pi_out=0.02,
    r_min=0.7,
    r_max=30.0,
):
    """Exact 1D generative first-return log-Bayes factor Delta_L = log p(Y | F) - log p(Y | new_place).

    Evaluated across ALL M rays (never dropping unsupported rays!):
      - Uninformative new-place baseline: uniform density 1 / (r_max - r_min) per ray.
      - Candidate map F: ray-march exact first front-facing zero crossing rho*(F) for EVERY ray:
          1. If rho*(F) is finite (ray intersects a front-facing surface in F):
             - Exact 1D first-return mixture: (1 - pi_out) * N(rho_obs | rho*(F), sigma_rho^2) + pi_out / L.
             - Automatically rewards true surface matches (+4..+5 nats/ray) AND penalizes BOTH
               occlusion contradictions (rho*(F) << rho_obs: ray pierced a known wall!) AND
               free-space contradictions (rho_obs << rho*(F): wall appeared in front of known wall!)
               by log(pi_out) (~ -3.9 nats/ray) with ZERO ad-hoc survival gates!
          2. If rho*(F) is NaN (no crossing in F):
             - Check F(y_hit) at the observed hit point: if the hit falls inside KNOWN carved free
               space (supported & F(y_hit) > +h), that contradicts F's empty air -> outlier branch log(pi_out)!
             - Otherwise (genuinely unobserved space): exact uninformative baseline (delta = 0.0 nats).
    """
    origins = np.asarray(origins, dtype=np.float64)
    dirs = np.asarray(dirs, dtype=np.float64)
    ranges = np.asarray(ranges, dtype=np.float64)
    n = len(ranges)
    span = float(r_max - r_min)
    log_base = -np.log(span)
    log_out = np.log(pi_out) + log_base

    # 1) Exact first-visible-return ray casting over ALL M rays
    rho_pred = field.cast_rays(origins, dirs, r_min=r_min, r_max=r_max)
    has_pred = np.isfinite(rho_pred)
    err = np.where(has_pred, ranges - rho_pred, 0.0)
    log_norm = -0.5 * np.log(2.0 * np.pi * sigma_rho * sigma_rho) - 0.5 * (err / sigma_rho) ** 2
    log_pred_mix = np.logaddexp(np.log(1.0 - pi_out) + log_norm, log_out)

    # 2) For rays with no crossing, check if observed hit contradicts KNOWN free space (F > +h)
    hits = origins + dirs * ranges[:, None]
    f_hit, _, sup_hit, _ = field.eval_value_and_grad(hits)
    in_known_free = (~has_pred) & sup_hit & (f_hit > field.h)

    log_p = np.where(has_pred, log_pred_mix, np.where(in_known_free, log_out, log_base))
    delta_per_ray = log_p - log_base

    # Diagnostics (NOT gates!)
    margin = 2.0 * field.h
    occ_viol = has_pred & (rho_pred < ranges - margin)
    front_viol = has_pred & (rho_pred > ranges + margin)
    matched = has_pred & (np.abs(err) <= margin)
    hit_only_med_cm = (
        float(100.0 * np.median(np.abs(err[has_pred]))) if has_pred.any() else None
    )
    return dict(
        n_rays=int(n),
        predicted_crossings=int(has_pred.sum()),
        matched_within_2h=int(matched.sum()),
        occlusion_contradictions=int(occ_viol.sum()),
        freespace_contradictions=int(front_viol.sum() + in_known_free.sum()),
        hit_only_median_cm=hit_only_med_cm,
        mean_log_bf_per_ray=float(delta_per_ray.mean()),
        total_log_bf=float(delta_per_ray.sum()),
    )
