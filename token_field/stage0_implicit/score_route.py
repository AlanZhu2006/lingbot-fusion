"""Post-run scoring of frozen Track B, native FAST-LIO2 and archived LingBot rows."""
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from token_field.bench.run_fastlio_ring_sweep import ARCHIVE, RUN, common_data
from token_field.m1.oq_metrics import trajectory
from .full_route import OUT, RINGS, RAW_ROOT, base_matrices
from .oq01_io import load_oq01_calib


def read(path):
    return json.loads(path.read_text())


def sample(t, T, q):
    assert np.all(np.diff(t) > 0) and t[0] <= q[0] <= q[-1] <= t[-1]
    result = np.tile(np.eye(4), (len(q), 1, 1))
    result[:, :3, :3] = Slerp(t, Rotation.from_matrix(T[:, :3, :3]))(q).as_matrix()
    result[:, :3, 3] = np.column_stack([np.interp(q, t, x) for x in T[:, :3, 3].T])
    return result


def valid_spin_truth(raw, times):
    idx = np.searchsorted(raw[:, 0], times).clip(1, len(raw)-1)
    mask = ((times >= raw[0, 0]) & (times <= raw[-1, 0]) &
            (raw[idx, 0]-raw[idx-1, 0] < .25))
    truth = sample(raw[:, 0], base_matrices(raw), times[mask]) @ load_oq01_calib()['T_bl']
    return mask, truth


def delta(a, b):
    if isinstance(a, dict):
        return max(delta(v, b[k]) for k, v in a.items())
    if isinstance(a, list):
        return max(delta(v, w) for v, w in zip(a, b, strict=True))
    return abs(a-b)


def main():
    camera_t, camera_truth, T_cl = common_data()
    raw = np.loadtxt(RAW_ROOT/'raw/gt-tum.txt')
    spin_t = np.loadtxt(RAW_ROOT/'input/scan_index.txt')[:, 1]
    assert len(spin_t) == 2893
    mask, truth = valid_spin_truth(raw, spin_t)
    extra = RAW_ROOT.parent/'token-field-sota-bench/fast_lio_extra'
    lingpath = RAW_ROOT.parent/'stage0-lingbot-v2-h200/out/oq01.json'
    sweep = read(extra/'summary.json')['results']
    ling = read(lingpath)
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    assert digest == ling['packet_sha256']
    report = dict(protocol=dict(
        spin_count=len(spin_t), spin_times='raw physical spin ends, shared across ring counts',
        spin_count_scored=int(mask.sum()), excluded_spin_ids=np.flatnonzero(~mask).tolist(),
        spin_last_end_s=float(spin_t[-1]), tls_last_s=raw[-1, 0],
        spin_truth='SLERP/linear interpolation of bracketed TLS base pose (gap <0.25s), then T_base_lidar',
        spin_length_m=float(np.linalg.norm(np.diff(truth[:,:3,3],axis=0),axis=1).sum()),
        camera_length_m=float(np.linalg.norm(np.diff(camera_truth[:,:3,3],axis=0),axis=1).sum()),
        estimate_count_per_ring=2893, camera_interpolation_for_offline_scoring_only=True,
        time_measurement='Wall time per process from first spin read to last map integration; one BLAS thread per worker, five rings run concurrently. Field timing measures a separate paired fixed-input replay.',
        trajectory_npz='t=Unix seconds at spin end; T_world_lidar=float64 local-to-world SE(3); v_world=m/s; bias_acc_gyro columns ba[m/s^2] then bg[rad/s].',
        camera_source=str(ARCHIVE.relative_to(RAW_ROOT.parents[1])), sha256=digest,
        camera_times_s=camera_t.tolist(), camera_count=len(camera_t),
        camera_truth='manifest cam0 order and T_world_cam; SLERP/linear lidar pose at timestamp, then inverse(T_cam_lidar)',
        metrics='Unscaled proper rigid and fitted Sim(3) position RMSE; end/max after full first-pose SE(3) alignment; RPE relative SE(3) translation and angle RMS, every start to first GT polyline crossing 10/50 m.',
        track_b_inputs='raw rings modulo stride, continuous IMU through spin end, one interpolated start-pose anchor, zero velocity prior mean; immutable scan-end publications, no loop factors',
        long_report='reports/long-oxford/RESULTS.md: 578 common keyframes; FAST-LIO2 rigid ATE 0.0547 m, end 0.2165 m, RPE10/50 0.0301/0.1224 m',
        fast_reference=str((extra/'summary.json').relative_to(RAW_ROOT.parents[1])),
        lingbot_source=str(lingpath.relative_to(RAW_ROOT.parents[1])),
        lingbot_gauges='live integrates incremental displacement at current scale; map rescales all history by final scale. A8 uses an eight-image startup, A1 uses one.'),
        track_b={}, fast_lio2={}, lingbot={})
    report['field_verification'] = read(OUT/'field_verification.json')
    old = read(OUT/'report.json')
    checks = {k:delta(old[k], v) for k,v in report['field_verification'].items() if k in old}
    assert max(checks.values()) < 1e-10 and report['field_verification']['probe2_false_loop']['zero_threshold_100pct_separation']
    report['probe_max_abs_delta_from_archive'] = checks
    report['field_only_timing'] = read(OUT/'field_timing.json')
    report['initialization_diagnostics'] = read(OUT/'initialization.json')
    for ring in RINGS:
        k = f'{ring}r'
        name = f'ring{ring:02}'
        path = OUT/'trajs_full'/f'{k}.npz'
        with np.load(path) as data:
            t, est = data['t'], data['T_world_lidar']
            assert np.array_equal(t,spin_t) and np.all(np.isfinite(est))
            np.testing.assert_allclose(np.linalg.det(est[:,:3,:3]), 1.,atol=1e-8,rtol=0)
            report['track_b'][k] = dict(spin_end=trajectory(est[mask],truth),
                camera=trajectory(sample(t, est, camera_t) @ np.linalg.inv(T_cl), camera_truth),
                final_ba=data['bias_acc_gyro'][-1,:3].tolist(), final_bg=data['bias_acc_gyro'][-1,3:].tolist(),
                num_vertices=int(data['num_vertices']), ms_per_spin=float(data['ms_per_spin']),
                elapsed_s=float(data['elapsed_s']), peak_process_rss_mib=float(data['peak_process_rss_mib']),
                trajectory_file=str(path.relative_to(OUT)))
        poses_path = (extra if ring in (32,4) else RUN)/name/'poses.txt'
        rows = np.loadtxt(poses_path)
        t, est = rows[:,0], base_matrices(rows)
        cam = trajectory(sample(t, est, camera_t) @ np.linalg.inv(T_cl),camera_truth)
        diff = delta(cam, sweep[name]['metrics'])
        assert diff < 1e-9, (name,diff)
        valid, ref = valid_spin_truth(raw, t)
        report['fast_lio2'][k] = dict(camera=cam, native_spin_end=trajectory(est[valid], ref),
            n_native=len(t), n_native_scored=int(valid.sum()), camera_archive_max_abs_delta=diff,
            trajectory_file=str(poses_path.relative_to(RAW_ROOT.parents[1])))
    for name,v in ling['routes'].items():
        report['lingbot'][name] = dict(raw_rgb=v['raw_rgb'],ms_per_rgb_frame=v['ms_per_frame'],
            **{label:row for label,row in v['gauge_probes'].items()
               if label.split('_')[0] in ('4r','8r','16r') and 'burst' not in label})
    file = OUT/'full_route_report.json'
    temp = file.with_suffix('.partial')
    temp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    temp.replace(file)


if __name__ == '__main__':
    main()
