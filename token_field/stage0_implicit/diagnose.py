"""Offline TLS diagnostics. Nothing from this module is imported by the tracker."""
import json

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from .full_route import OUT, RAW_ROOT, base_matrices
from .oq01_io import OQ01SpinReader, load_oq01_calib, load_oq01_imu
from .score_route import sample, trajectory, valid_spin_truth
from .scalar_field import SharedScalarField


def summarize_estimate(t, est, raw):
    valid, gt = valid_spin_truth(raw, t)
    est = est[valid]
    first = gt[0] @ np.linalg.inv(est[0]) @ est
    rot_error = Rotation.from_matrix(first[:,:3,:3] @ gt[:,:3,:3].transpose(0,2,1))
    up_cos = rot_error.as_matrix()[:,2,2]
    return dict(metrics=trajectory(est,gt),
                spin0_orientation_deg=np.rad2deg(Rotation.from_matrix(est[0,:3,:3] @ gt[0,:3,:3].T).magnitude()),
                spin_indices=[1, 5, 20, 100, len(gt)-1],
                tilt_deg_after_first_alignment=np.rad2deg(np.arccos(np.clip(up_cos[[1,5,20,100,-1]], -1.,1.))).tolist(),
                end_error_world_xyz_m=(first[-1,:3,3]-gt[-1,:3,3]).tolist())


def motion(raw, c, imu, t0, t_end):
    # Triangularly weighted second differences correspond to integrated
    # acceleration. Model a_gt = R(f_measured - ba) + g.
    tt = np.arange(t0, t_end, .005)
    wi = sample(raw[:,0], base_matrices(raw), tt) @ c['T_bl'] @ c['T_li']
    a = np.stack([np.interp(tt, imu['t'], x) for x in imu['acc'].T],axis=1)
    w = (1.-np.abs(np.arange(-99,100))/100)/100
    R,p = wi[:,:3,:3], wi[:,:3,3]
    rows, y = [], []
    for i in range(100,len(tt)-100,30):
        sl = slice(i-99,i+100)
        rows.append(np.column_stack([np.einsum('n,nij->ij',w,R[sl]), -np.eye(3)]))
        gt_acc = (p[i+100]-2*p[i]+p[i-100]) / .25
        y.append(np.einsum('n,nij,nj->i',w,R[sl],a[sl])-gt_acc)
    rows, y = np.vstack(rows), np.ravel(y)
    fit = np.linalg.lstsq(rows,y,rcond=None)[0]
    bias = np.linalg.lstsq(rows[:,:3],y-rows[:,3:]@[0.,0.,-9.81],rcond=None)[0]
    return dict(duration_s=t_end-t0, bias_given_vertical_g_m_s2=bias.tolist(),
                joint_fit_ba=fit[:3].tolist(), joint_fit_g=fit[3:].tolist(),
                mean_first_2s_acc=a[:400].mean(0).tolist(), mean_first_2s_speed_vector=((p[400]-p[0])/2).tolist(),
                interp_acc_at_t0=a[0].tolist(), interp_acc_norm_at_t0=float(np.linalg.norm(a[0])),
                imu_velocity_at_t0_m_s=((p[1]-p[0])/(tt[1]-tt[0])).tolist())


def main():
    raw = np.loadtxt(RAW_ROOT/'raw/gt-tum.txt')
    source = np.loadtxt(RAW_ROOT/'raw/imu.csv',delimiter=',',skiprows=1)
    imu = load_oq01_imu()
    c = load_oq01_calib()
    r = OQ01SpinReader()
    cfg = yaml.safe_load((RAW_ROOT/'input/fast.yaml').read_text())['mapping']
    report = dict(T_il=c['T_il'].tolist(), T_bl=c['T_bl'].tolist(),
        imu_header=imu['header'], first_record_acc=imu['acc'][0].tolist(),
        first_record_acc_norm=float(np.linalg.norm(imu['acc'][0])),
        raw_vs_staged_max_abs_acc=float(np.max(abs(source[:,2:5]-imu['acc']))),
        raw_vs_staged_max_abs_gyro=float(np.max(abs(source[:,5:]-imu['gyr']))),
        fast_extrinsic_max_abs_delta=float(max(np.max(abs(c['T_il'][:3,:3].ravel()-cfg['extrinsic_R'])),
                                               np.max(abs(c['T_il'][:3,3]-cfg['extrinsic_T'])))),
        model='a_world = R_world_imu (f_meas - ba) + [0,0,-9.81]. TLS estimates below are offline diagnostics.',
        fits={}, controls={})
    # A scan in its own sensor frame tests the zero-level premise without TLS.
    spin = r.read_spin(500)
    select = np.linspace(0, len(spin['pts'])-1, 2500,dtype=int)
    points = spin['pts'][select]
    ranges = spin['range'][select]
    field = SharedScalarField()
    field.integrate_rays(np.zeros_like(points),points/ranges[:,None],ranges)
    f, grad, valid, _ = field.eval_value_and_grad(points)
    norm = np.linalg.norm(grad,axis=1)
    valid &= norm > 0
    discrepancy = f[valid]/norm[valid]
    report['zero_level_at_own_integrated_returns'] = dict(spin=500,n=int(valid.sum()),
        median_signed_normal_distance_m=float(np.median(discrepancy)),
        median_absolute_normal_distance_m=float(np.median(abs(discrepancy))),
        positive_fraction=float(np.mean(discrepancy>0)))
    for start in (0,500):
        report['fits'][str(start)] = motion(raw,c,imu,r.index[start,0],r.index[start+499,1])
    historical = json.loads((OUT/'report.json').read_text())['probe4_tracking_500spins']
    report['historical_500'] = historical
    report['interpretation'] = (
        'The archived slice starts at spin 500 and its old velocity seed used GT at the next spin. '
        'The ratio of endpoint error to path length is not a measured initial attitude. The controlled '
        'zero-level replay starts within 0.16 degrees of the frame-0 attitude, then tilts during tracking. '
        'A trilinear field of weighted projective-band and free-space observations can have a nonzero '
        'level at an actual return. Penalizing that level as pose error repeatedly displaces the growing map. '
        'Holding per-pose support, centroids, normals, initialization and weighting fixed and restoring '
        'F(centroid)/norm(grad) reproduces the large predominantly vertical drift. The fixed vertical-gravity '
        'TLS/IMU fit is diagnostic only. Neither that fit nor GT velocity enters tracking.')
    report['startup_covariance_std'] = dict(v_m_s=3., gyro_bias_rad_s=.05, acc_bias_m_s2=1.)
    report['startup_neighborhood'] = (
        'Two raw scans with shared initial-velocity parameter at actual firing times. '
        'Use azimuth neighbors and adjacent retained physical rings to cover a surface patch at every density. '
        'Pre-start force alignment is only used in the separate identity-origin experiment.')
    controls = dict(
        zero_v_archived_prior='s500_500_64r_archived',
        zero_v_broad_prior='s500_500_64r_unseeded_broad',
        relative_covariance_only='s500_500_64r_cloned',
        relative_covariance_plus_centroids='s500_500_64r_return',
        velocity_seed_zero_level='s500_500_64r_seed_zerolevel',
        velocity_seed_uncentered_tangent='s500_500_64r_seed_uncentered',
        velocity_seed_return_level='s500_500_64r_broad',
        velocity_seed_return_level_16r='s500_500_16r_broad',
        velocity_seed_return_level_8r='s500_500_8r_broad',
        velocity_seed_return_level_4r='s500_500_4r_broad',
        gravity_only_origin_first_500_64r='s0_500_64r_broad_identity')
    for key,name in controls.items():
        with np.load(OUT/'diagnostics'/f'{name}.npz') as d:
            res = summarize_estimate(d['t'],d['T_world_lidar'],raw)
            res['final_ba'], res['final_bg'] = d['bias_acc_gyro'][-1,:3].tolist(),d['bias_acc_gyro'][-1,3:].tolist()
            res['ms_per_spin'] = float(d['ms_per_spin'])
            report['controls'][key] = res
    with np.load(OUT/'trajs_full/64r.npz') as d:
        report['controls']['frame0_anchor_first_500_64r'] = summarize_estimate(d['t'][:500],d['T_world_lidar'][:500],raw)
    report['controls_note'] = ('All controls are causal and use the same physical data. Zero-v controls begin with the velocity prior mean and immediately build the map. '
        'The velocity-seed 64r rows share all settings except the surface likelihood. The uncentered tangent adds F(center)/norm(grad) at identical per-pose support, correspondences, gradients and noise. The identity run uses only pre-start IMU for its initial up direction.')
    r.close()
    (OUT/'initialization.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
