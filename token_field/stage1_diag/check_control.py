import json
import numpy as np
from .assets import OUT, RUN
from .run_stage1 import write


def check():
    results = {}
    archive = RUN / "stage1-operator1-cpu-v2"
    for rings in (64, 8):
        key = f"oq01_A1_{rings}r"
        current, archived = [json.loads((p / (key + ".json")).read_text())
                             for p in (OUT / "D1-a", archive)]
        deltas = {}
        for stream in ("live", "map"):
            a, b = current[stream], archived[stream]
            for metric in ("rigid_ate_m", "sim3_ate_m", "end_m", "max_m", "length_m"):
                deltas[f"{stream}/{metric}"] = abs(a[metric] - b[metric])
            for metric in ("rpe10", "rpe50"):
                for unit in ("m", "deg"):
                    deltas[f"{stream}/{metric}/{unit}"] = abs(a[metric][unit] - b[metric][unit])
        with np.load(OUT / "D1-a" / (key + ".npz")) as a, np.load(archive / (key + ".npz")) as b:
            same = set(a.files) == set(b.files) and all(
                a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and
                a[k].tobytes() == b[k].tobytes() for k in a.files)
        results[key] = dict(max_metric_delta=max(deltas.values()), deltas=deltas, all_arrays_bitwise=same)
    write(OUT / "reproduction.json", results)
    assert all(v["max_metric_delta"] <= 1e-6 for v in results.values()), results
    print(results)


if __name__ == "__main__":
    check()
