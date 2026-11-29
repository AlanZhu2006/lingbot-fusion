"""Pre-fit consistency of the frozen S3-2 chain and PnP observation."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from token_field.stage3_loop.integrity import digest
from token_field.stage3_loop.s32_pgo import adj, invT, log6

S32 = ROOT / "runs/s32-pgo-20261129"
OUT = ROOT / "runs/s33-pgo-helmert-20261129"
RINGS = (64, 16, 8, 4, 0)
ANCHOR, QUERY = 36, 300
READING = "H-OD is supported if chi2/6 > 10 in >=4/5 cases. The Helmert-scaled PGO is adopted as Operator 3 v1 if corrected-map suffix RMSE falls vs D2 on >=4/5 cases and whole-route corrected-map ATE does not rise >5% vs D2 on any case. n=1 loop event."


def diagnose(rings):
    label = f"oq01_A1_{rings}r"
    files = [S32 / "reanchor" / (label + ext) for ext in (".odom.npz", ".graph.json")]
    with np.load(files[0]) as data:
        edges = data["Z"][ANCHOR:QUERY]
        covs = data["cov"][ANCHOR:QUERY]
        poses = data["native_live"][ANCHOR:QUERY + 1]
    receipt = json.loads(files[1].read_text())
    pnp = np.array(receipt["loop_pose"])
    pnp_cov = np.array(receipt["loop_cov_right"])
    assert (receipt["old"], receipt["current"]) == (ANCHOR, QUERY)
    assert len(edges) == len(covs) == 264
    chain = np.eye(4)
    chain_cov = np.zeros((6, 6))
    for edge, cov in zip(edges, covs):
        transport = adj(invT(edge))
        chain_cov = transport @ chain_cov @ transport.T + cov
        chain = chain @ edge
    # The exporter uses transpose-based SE(3) inverses. Products of those
    # stored edges retain tiny accumulated rotation orthogonality errors.
    np.testing.assert_array_equal(edges, invT(poses[:-1]) @ poses[1:])
    endpoint_gap = np.max(np.abs(chain - np.linalg.solve(poses[0], poses[-1])))
    # Independent backward sum transports each edge directly to the query.
    to_query = np.eye(6)
    backward_chain = np.eye(4)
    direct = np.zeros_like(chain_cov)
    for edge, cov in zip(edges[::-1], covs[::-1]):
        direct += to_query @ cov @ to_query.T
        to_query = to_query @ adj(invT(edge))
        backward_chain = edge @ backward_chain
    np.testing.assert_allclose(chain, backward_chain, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(chain_cov, direct, atol=1e-14, rtol=2e-10)
    for cov in (chain_cov, pnp_cov):
        np.testing.assert_allclose(cov, cov.T, atol=1e-14, rtol=1e-12)
        np.linalg.cholesky(cov)
    error = log6(invT(pnp) @ chain)
    total = chain_cov + pnp_cov
    direction = np.linalg.solve(total, error)
    chi2 = float(error @ direction)
    whitened = np.linalg.solve(np.linalg.cholesky(total), error)
    np.testing.assert_allclose(whitened @ whitened, chi2)
    components = {}
    for name, cov in (("chain", chain_cov), ("pnp", pnp_cov)):
        components[name] = dict(
            whitened_trace=float(np.trace(np.linalg.solve(total, cov)) / 6),
            along_residual=float(direction @ cov @ direction / chi2),
        )
    for key in components["chain"]:
        np.testing.assert_allclose(components["chain"][key] + components["pnp"][key], 1)
    ratio = chi2 / 6
    return dict(
        ring_count=rings, odometry_edges=len(edges), e_log_right=error.tolist(),
        endpoint_matrix_max_abs_gap=float(endpoint_gap),
        T_chain=chain.tolist(), T_pnp=pnp.tolist(), Sigma_chain=chain_cov.tolist(),
        Sigma_pnp=pnp_cov.tolist(), shares=components, chi2=chi2, chi2_per_6=ratio,
        s_odo=max(1.0, ratio), unit_floor_applied=ratio < 1, above_10=ratio > 10,
        input_sha256={str(p.relative_to(ROOT)): digest(p) for p in files},
    )


if __name__ == "__main__":
    assert (OUT / "predeclared_reading.md").read_text().strip() == READING
    assert (OUT / "protected-before.sha256").is_file()
    cases = {str(k): diagnose(k) for k in RINGS}
    hits = sum(case["above_10"] for case in cases.values())
    result = dict(reading=READING, cases=cases, cases_above_10=hits, H_OD_supported=hits >= 4,
                  coordinates="Right-local at query camera, omega (rad) then v (m). Independent edge marginals.",
                  shares="Whitened trace is tr((C+P)^-1 component)/6. Along-residual uses u=(C+P)^-1 e and u^T component u / chi2.")
    with (OUT / "pre_pgo_diagnosis.json").open("x") as fp:
        json.dump(result, fp, indent=2, allow_nan=False)
        fp.write("\n")
    for k, case in cases.items():
        print(k, case["chi2"], case["chi2_per_6"], case["shares"])
