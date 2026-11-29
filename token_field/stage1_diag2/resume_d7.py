"""Read the D7 traces and predict the left-hold quadrature error from analytic motion."""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round3_report import WORK, verify_d7, checksum, round2


def angular_state(d, t):
    amp,hz,phase = d["extrinsic_xyz_roll_pitch_yaw_amplitude_rad_frequency_hz_phase_rad"]
    freq = 2*np.pi*np.array(hz)
    arg = t[...,None]*freq+phase
    angles = amp*np.sin(arg)
    # Rz Ry Rx gives the world angular velocity as the sum of the three
    # angle rates about the current world axes of their elementary rotations.
    dr,dp,dy = np.moveaxis(amp*freq*np.cos(arg),-1,0)
    pitch,yaw = angles[...,1], angles[...,2]
    world = np.stack((dr*np.cos(yaw)*np.cos(pitch)-dp*np.sin(yaw),
                      dr*np.sin(yaw)*np.cos(pitch)+dp*np.cos(yaw),
                      dy-dr*np.sin(pitch)),axis=-1)
    R = Rotation.from_euler("xyz",angles.reshape(-1,3)).as_matrix().reshape(t.shape+(3,3))
    return R,world

def translation(d, t):
    amp,hz,phase = d["position_amplitude_m_frequency_hz_phase_rad"]
    freq = 2*np.pi*np.array(hz)
    arg = t[...,None]*freq+phase
    return amp*freq*np.cos(arg), -(amp*freq**2)*np.sin(arg)

def hat(x):
    A = np.zeros(x.shape[:-1]+(3,3))
    for i,j,k in [(0,1,2),(1,2,0),(2,0,1)]:
        A[...,i,j] = -x[...,k]
        A[...,j,i] = x[...,k]
    return A

def diagnose():
    data,d = verify_d7()
    files = WORK/"D7"
    assert checksum(round2.ROOT/"token_field/stage1_diag/preintegration.py")==d["archived_factor_sha256"]
    cells = json.loads((files/"cells.json").read_text())["cells"]
    with np.load(files/"edge_trace.npz") as z:
        noisy, quiet = z["signed_whitened"], z["noiseless_signed_whitened"]
        s,e,rows = z["edge_start_s"],z["edge_end_s"],z["rows"].tolist()
    assert np.array_equal(e[:-1], s[1:]) and s[0]==0 and e[-1]==60
    assert np.allclose(e-s,0.1,rtol=0,atol=1e-14)
    assert np.isfinite(noisy).all() and np.isfinite(quiet).all()
    for k,(v,cell) in enumerate(zip(noisy,cells,strict=True)):
        assert cell["spawn_key"]==[k] and cell["edges"]==len(s)
        assert np.array_equal(np.mean(v*v,axis=0),[cell["mean_squared_whitened"][key] for key in rows])
    # Each left-held rate has a local dt^2/2 derivative error. Transported
    # over one edge, the leading attitude error is dt/2 times the change of
    # world angular velocity, expressed in the endpoint body coordinates.
    h,dt = d["edge_duration_s"],d["sample_dt_s"]
    t = s[:,None]+(e-s)[:,None]*(np.arange(40)+0.5)/40
    Rs,ws = angular_state(d,s)
    Re,we = angular_state(d,e)
    _,wm = angular_state(d,t)
    vs,acc_s = translation(d,s)
    ve,acc_e = translation(d,e)
    vm,acc_m = translation(d,t)
    g = np.array(d["world_gravity_m_per_s2"])
    delta_r = (dt/2) * np.einsum("nji,nj->ni",Re,we-ws)
    # Velocity also receives the orientation integration error inside the
    # edge. Cross-products below are evaluated in world axes before changing
    # to the edge-start velocity coordinates.
    vel_world = acc_e-acc_s + h*np.cross(wm-ws[:,None,:],acc_m-g).mean(axis=1)
    delta_v = (dt/2) * np.einsum("nji,nj->ni",Rs,vel_world)
    # Independent continuous-time nominal whitening of these six rows using
    # midpoint quadrature and the analytic remaining specific-force impulse.
    gyro,acc = d["kalibr_densities"][:2]
    impulse = ve[:,None,:]-vm-g*(e[:,None]-t)[...,None]
    B = -Rs.transpose(0,2,1)[:,None]@hat(impulse)
    cv_r = gyro**2*h * (B.mean(axis=1)@Re)
    cov = np.zeros((len(s),6,6))
    cov[:,:3,:3] = np.eye(3)*gyro**2*h
    cov[:,3:,3:] = h*(np.eye(3)*acc**2 + gyro**2*(B@B.swapaxes(-1,-2)).mean(axis=1))
    cov[:,3:,:3] = cv_r
    cov[:,:3,3:] = cv_r.transpose(0,2,1)
    pred = np.linalg.solve(np.linalg.cholesky(cov),np.column_stack((delta_r,delta_v))[...,None])[...,0]
    def corr(a,b):
        return float(np.corrcoef(a,b)[0,1])
    axes = {}
    for i,key in enumerate(rows[:6]):
        q = quiet[:,i]
        centered = noisy[:,:,i]-q
        axes[key] = dict(raw=float(np.mean(noisy[:,:,i]**2)),deterministic=float(np.mean(q**2)),
                         centered=float(np.mean(centered**2)),cross=float(2*np.mean(centered*q)),
                         predicted_vs_noiseless_correlation=corr(pred[:,i],q),
                         predicted_vs_noiseless_normalized_rms=float(np.linalg.norm(pred[:,i]-q)/np.linalg.norm(q)))
    max_rate = float(np.linalg.norm(wm,axis=2).max())
    return dict(trace_shape=list(noisy.shape),replicate_tables_verified=len(cells),saved_files_sha256={
        p.name:checksum(p) for p in sorted(files.iterdir()) if p.is_file()},
        reran_simulation=False,raw_failed_triplets=data["failing_triplets"],raw_failed_rows=data["failing_rows"],
        analytic_predictor="Leading left-endpoint rectangle error of the analytic signals and accumulated attitude error in velocity; independently whitened by first-order continuous covariance using 40 midpoint quadrature samples. No estimator integration or Monte Carlo replicates executed.",
        axes=axes,peak_sampled_true_rate_rad_s=max_rate,
        peak_true_tick_rotation_rad=max_rate*dt,
        noiseless_rotation_right_jacobian_covariance_relative_effect_bound=(max_rate*dt)**2/12,
        jacobian_reading="At truth, initial bias minus linearization bias is zero and factor()'s state Jacobians do not enter its residual. Gyro covariance in integrate() transports prior noise by D.T and injects per-tick sg^2 dt Jr Jr.T. The transverse eigenvalue of Jr Jr.T is sinc(theta/2)^2, longitudinal eigenvalue 1. The reported bound concerns the sampled nominal motion. Centered row moments do not test all cross-covariances.")
