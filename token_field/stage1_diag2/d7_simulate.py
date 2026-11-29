"""D7 synthetic test of the archived, left-held Forster IMU factor."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
ENV = Path("/home/asus/miniconda3/envs/lingbot-map")
assert Path(sys.executable) == ENV / "bin/python" and sys.flags.isolated and sys.dont_write_bytecode
assert np.__version__ == "2.2.6" and Path(np.__file__).is_relative_to(ENV)
assert all("site-packages" not in p or Path(p).is_relative_to(ENV) for p in sys.path)
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert all(os.environ[k] == "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
sys.path.insert(0, str(ROOT))
from token_field.stage1_diag import assets
from token_field.stage1_diag.preintegration import Node, integrate

OUT = ROOT / "runs/stage1-diag2-20261128/round3/D7"
RATE = 400
DURATION = 60
TICKS_PER_EDGE = 40
REPLICATES = 8
SEED = 20261128
GRAVITY = np.array([0., 0., -9.81])
POSITION = [[0.60, 0.35, 0.12], [0.23, 0.31, 0.41], [0.10, 0.70, 1.10]]
ATTITUDE = [[0.20, 0.16, 0.35], [0.19, 0.27, 0.21], [0.30, 0.80, 1.40]]
ROW_GROUPS = ["rotation", "velocity", "position", "gyro_bias", "accel_bias"]
ROWS = [group + "_" + axis for group in ROW_GROUPS for axis in "xyz"]
GROUPS = {name: slice(3*i, 3*i+3) for i, name in enumerate(ROW_GROUPS)}
GROUPS.update(kinetic_9=slice(0, 9), bias_walk_6=slice(9, 15), all_15=slice(0, 15))
RANGE = [0.80, 1.25]


def write_json(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def kinematics(t, parameters):
    amp, hz, phase = np.asarray(parameters)
    omega = 2 * np.pi * hz
    arg = t[:, None] * omega + phase
    value = amp * np.sin(arg)
    rate = amp * omega * np.cos(arg)
    return value, rate, -omega**2 * value


def trajectory(t):
    pos, vel, acc = kinematics(t, POSITION)
    angles, rates, _ = kinematics(t, ATTITUDE)
    roll, pitch, _ = angles.T
    dr, dp, dy = rates.T
    # Lowercase 'xyz' is extrinsic xyz, giving R_world_body = Rz Ry Rx.
    attitude = Rotation.from_euler("xyz", angles).as_matrix()
    omega = np.column_stack((dr - dy*np.sin(pitch),
                             dp*np.cos(roll) + dy*np.cos(pitch)*np.sin(roll),
                             -dp*np.sin(roll) + dy*np.cos(pitch)*np.cos(roll)))
    specific_force = np.einsum("nji,nj->ni", attitude, acc - GRAVITY)
    return pos, vel, attitude, specific_force, omega


def residuals(t, knots, pos, vel, attitude, acc, gyro, biases, densities):
    nodes = [Node(attitude[k], np.r_[pos[k], vel[k], biases[k]]) for k in knots]
    result = []
    for i, (k, m) in enumerate(zip(knots[:-1], knots[1:])):
        measurement = integrate(t, acc, gyro, t[k], t[m], densities, biases[k])
        result.append(measurement.factor(nodes[i], nodes[i+1], GRAVITY)[0])
    return np.asarray(result)


def summarize(values):
    # Each row (or group) has equal weight over components, edges and replicates.
    return {**dict(zip(ROWS, np.mean(values, axis=(0, 1)).tolist())),
            **{name: float(np.mean(values[:, :, sel])) for name, sel in GROUPS.items()}}


def checks(values):
    return {name: RANGE[0] <= value <= RANGE[1] for name, value in values.items()}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    densities = assets.noise("oq01")
    sigma_white, sigma_walk = np.repeat(densities[:2], 3), np.repeat(densities[2:], 3)
    ticks = np.arange(RATE * DURATION + 1)
    t = ticks / RATE
    knots = ticks[::TICKS_PER_EDGE]
    assert knots[-1] == ticks[-1]
    design = dict(
        case="D7", duration_s=DURATION, sample_rate_hz=RATE, sample_dt_s=1/RATE,
        edges_per_realization=len(knots)-1, edge_duration_s=TICKS_PER_EDGE/RATE,
        realizations=REPLICATES, master_seed=SEED, rng="SeedSequence.spawn then Generator(PCG64(child))",
        input="Only assets.noise('oq01') reads real calibration. All motion and IMU observations are synthetic.",
        trajectory="For each axis q = amplitude * sin(2*pi*frequency*t + phase).",
        position_amplitude_m_frequency_hz_phase_rad=POSITION,
        extrinsic_xyz_roll_pitch_yaw_amplitude_rad_frequency_hz_phase_rad=ATTITUDE,
        world_gravity_m_per_s2=GRAVITY.tolist(),
        reference="Analytic p, p-dot, R=Rz(yaw)Ry(pitch)Rx(roll). "
                  "Body gyro is vee(R-transpose R-dot), specific force is R-transpose(p-double-dot - gravity). "
                  "Use realized endpoint biases and true initial bias as linearization point for every edge.",
        raw_sample_convention="At t_k take instantaneous analytic signals and the Brownian bias b_k. "
                              "Draw independent per-axis interval white noise with SD density/sqrt(dt); "
                              "the archived integrate uses the measurement on [t_k,t_{k+1}). "
                              "The final endpoint has a state and no measurement. No shared measured ticks between edges.",
        bias_model="Start with b_0=0. Add independent N(0,density^2 dt) increments for the exact "
                   "sampled continuous Brownian path. External generator supplies all true endpoint biases.",
        density_order=["gyro_white", "accel_white", "gyro_walk", "accel_walk"],
        density_units=["(rad/s)/sqrt(Hz)", "(m/s^2)/sqrt(Hz)", "(rad/s)/sqrt(s)", "(m/s^2)/sqrt(s)"],
        kalibr_densities=densities.tolist(), white_sample_sd_gyr_acc=(densities[:2]*np.sqrt(RATE)).tolist(),
        bias_increment_sd_gyr_acc=(densities[2:]/np.sqrt(RATE)).tolist(),
        rows=ROWS, inclusive_decision_range=RANGE, statistic="Mean squared nominal Cholesky-whitened factor row at truth",
        pooling="Equal weight per component. Report individual rows, triplets, kinetic 9, bias 6 and all 15.",
        quadrature_control="Evaluate the identical smooth analytic motion once with zero measurement noise and "
                           "zero biases, retaining nominal whitening. Report E[q^2] and E[(z-q)^2] separately "
                           "from the prespecified uncentered decision E[z^2].",
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        archived_factor_sha256=hashlib.sha256((ROOT / "token_field/stage1_diag/preintegration.py").read_bytes()).hexdigest(),
        interpreter=sys.executable, numpy_version=np.__version__, numpy_path=np.__file__)
    # Exclusive create records the decision rule and inputs before generating the data.
    write_json("design.json", design)
    pos, vel, attitude, force, omega = trajectory(t)
    # Independent symmetric difference verifies the body-rate sign and reference frame.
    dt_check = 1e-5
    for check_t in (0.0, 4.7, 17.3, 59.9):
        times = np.array([check_t-dt_check, check_t, check_t+dt_check])
        check_p, check_v, check_R, check_f, check_w = trajectory(times)
        np.testing.assert_allclose((check_p[2]-check_p[0])/(2*dt_check), check_v[1], atol=1e-9)
        np.testing.assert_allclose((check_v[2]-check_v[0])/(2*dt_check), GRAVITY + check_R[1]@check_f[1], atol=1e-9)
        check_rotvec = Rotation.from_matrix(check_R[0].T@check_R[2]).as_rotvec()
        np.testing.assert_allclose(check_rotvec/(2*dt_check), check_w[1], atol=1e-9)
    zero_bias = np.zeros((len(t), 6))
    q = residuals(t, knots, pos, vel, attitude, force[:-1], omega[:-1], zero_bias, densities)
    samples = []
    cells = []
    for sequence in np.random.SeedSequence(SEED).spawn(REPLICATES):
        rng = np.random.Generator(np.random.PCG64(sequence))
        draws = (len(t)-1, 6)
        increments = rng.normal(size=draws) * (sigma_walk / np.sqrt(RATE))
        biases = np.vstack((np.zeros(6), np.cumsum(increments, axis=0)))
        deviations = biases[:-1] + rng.normal(size=draws) * (sigma_white * np.sqrt(RATE))
        sample = residuals(t, knots, pos, vel, attitude,
                           force[:-1]+deviations[:, 3:], omega[:-1]+deviations[:, :3],
                           biases, densities)
        samples.append(sample)
        cells.append(dict(spawn_key=list(sequence.spawn_key), edges=len(sample),
                          mean_squared_whitened=summarize(sample[None]**2)))
    z = np.asarray(samples)
    assert z.shape == (REPLICATES, len(knots)-1, 15) and np.isfinite(z).all()
    summary = summarize(z**2)
    passed = checks(summary)
    centered = summarize((z-q[None])**2)
    deterministic = summarize(q[None]**2)
    mcse = {k: float(np.std([c["mean_squared_whitened"][k] for c in cells], ddof=1) / np.sqrt(REPLICATES))
            for k in summary}
    with (OUT / "edge_trace.npz").open("xb") as stream:
        np.savez_compressed(stream, edge_start_s=t[knots[:-1]], edge_end_s=t[knots[1:]],
                            rows=ROWS, signed_whitened=z, noiseless_signed_whitened=q)
    write_json("cells.json", dict(cells=cells, design="design.json", edge_trace="edge_trace.npz"))
    result = dict(case="D7", design="design.json", cells="cells.json", edge_trace="edge_trace.npz",
                  realizations=REPLICATES, total_edge_draws=z.shape[0]*z.shape[1],
                  distinct_time_intervals=z.shape[1], inclusive_decision_range=RANGE,
                  mean_squared_whitened=summary, within_range=passed,
                  failing_rows=[k for k in ROWS if not passed[k]],
                  failing_triplets=[k for k in ROW_GROUPS if not passed[k]],
                  failing_pooled_blocks=[k for k in ("kinetic_9", "bias_walk_6") if not passed[k]],
                  monte_carlo_se_across_realizations=mcse,
                  noiseless_mean_squared_whitened=deterministic,
                  after_noiseless_subtraction_mean_squared_whitened=centered,
                  isolation="Known states, known gravity, known calibrated white densities and bias walks, "
                            "true edge-start bias, and no fitted state or VCE. The primary kinetic "
                            "rows include quadrature error from holding instantaneous samples on a moving trajectory.",
                  quadrature="Whitened noiseless values measure deterministic integration error at the same "
                             "motion and rate. The subtracted diagnostic also retains intra-edge bias drift, "
                             "noise-dependent covariance, nonlinear effects and stochastic error. The factor's "
                             "position covariance includes a per-tick Brownian bridge, absent in interval-held "
                             "accelerometer samples. Neither diagnostic changes the primary decision.")
    write_json("summary.json", result)
    print(json.dumps(dict(failing_rows=result["failing_rows"], failing_triplets=result["failing_triplets"],
                          pooled={k: summary[k] for k in ("kinetic_9", "bias_walk_6", "all_15")})))


if __name__ == "__main__":
    main()
