"""Evaluate the frozen radial point-pose verifier at archived field retirement."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from s36_verifier import verify
from dev_common import RUN, ROOT, PB, Trace, configure, save, replay, vg, guard
from token_field.stage3_loop.verify_inputs import candidates
from token_field.stage3_loop.verify_field import query_rays

OUT = RUN / "s36-v1rad-pgo-dev-20261129"
MANIFEST = OUT / "operator3_v1_candidate_verifier.sha256"


def check_manifest(manifest):
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", str(manifest)], cwd=ROOT, check=True)


def run(session, ring):
    guard()
    check_manifest(MANIFEST)
    check_manifest(PB / "dev_predictions.sha256")
    path, inputs = configure(session, ring)
    trace = Trace(path)
    with np.load(path) as z:
        chart, old_pose, release = z["camera0_from_initial_chart"], z["map"], z["map_release_t"]
    rows = [e for e in candidates(ring) if e["old_session"] == session]
    rays = query_rays(rows, ring)
    calibration = {s: json.loads((PB / f"dev_radial_{s}_{ring}.json").read_text())
                   for s in {e["query_session"] for e in rows}}
    completed = []

    class Complete(Exception):
        pass

    class Scorer(vg.VarianceGraph):
        def __init__(self, *args):
            super().__init__(*args, path=trace)

        def retire(self, flush=False):
            guard()
            key = self.cams[0][0] if len(self.cams) > 8 else None
            super().retire(flush)
            for e in (e for e in rows if e["old"] == key):
                assert self.last_time == release[key]
                np.testing.assert_allclose(chart @ self.mapped[key], old_pose[key], atol=1e-12, rtol=0)
                tag = e["id"]
                r = rays[tag]
                spin = r[-1]["scan"]
                source = calibration[e["query_session"]]
                cal = source["dev_queries"][str(spin)]
                assert spin in source["dev_excluded_spins"]
                assert not set(source["dev_calibration_spins"]).intersection(source["dev_excluded_spins"])
                prior = [s for s in source["dev_calibration_spins"] if s < spin]
                assert (prior[-1], len(prior)) == (cal["dev_latest_spin"], cal["dev_prior_spins"])
                bf, accept = verify(self.field, self.mapped[key] @ e["T"], r, cal["dev_sigma_rho_m"])
                old = json.loads((PB / f"dev_candidate_{tag}.json").read_text())
                assert trace.count == old["dev_seal_verified_solves"] and cal == old["dev_prior_calibration"]
                assert len(r[2]) == old["dev_n_rays"]
                assert bf == old["dev_radial_point_bf"], (tag, bf, old["dev_radial_point_bf"])
                completed.append(dict(study="dev", id=tag, ring=ring, query_session=e["query_session"],
                                      field_session=session, old=key, query=e["query"], scan=spin,
                                      n_rays=len(r[2]), sigma_rho_m=cal["dev_sigma_rho_m"],
                                      total_log_bf=bf, accepted=accept, last_calibration_spin=prior[-1]))
            if len(completed) == len(rows):
                raise Complete

    replay.EventGraphMAP = Scorer
    try:
        replay.replay("oq01", 1, ring, inputs=inputs)
    except Complete:
        pass
    assert sorted(x["id"] for x in completed) == sorted(e["id"] for e in rows)
    save(OUT / f"dev_point_{session}_{ring}r.json",
         dict(study="dev", archived_windows_verified=trace.count, scores=completed))
    print("dev", session, ring, len(completed), "exact point log BFs reproduced", flush=True)


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
