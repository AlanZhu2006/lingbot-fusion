"""Perturb C/D labels and remove their laser observations, then rebuild the exact writer inputs."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from prepare import build


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    results = []
    for split in ("test", "hmtest"):
        event = next(iter(sorted((a.root / "events").glob(split + "_*"))))
        file = event.name + ".npz"
        with tempfile.TemporaryDirectory() as folder:
            temp = Path(folder)
            source = temp / "source"
            source.mkdir()
            dest = temp / "built"
            dest.mkdir()
            (source / "event.json").write_text((event / "event.json").read_text())
            with np.load(event / "observations.npz") as obs:
                np.savez(
                    source / "observations.npz",
                    **{k: obs[k] for k in obs if k not in ("scan_5", "scan_6")},
                )
            with np.load(event / "reference.npz") as ref:
                depth = ref["depth"].copy()
            depth[5:] = 0.92
            np.savez(source / "reference.npz", depth=depth)
            build(
                source,
                a.root / "features" / file,
                a.root / "pin" / file,
                a.root / "flow" / file,
                None,
                dest,
            )
            original = a.root / "prepared_native" / event.name
            with (
                np.load(dest / "input.npz") as new,
                np.load(original / "input.npz") as old,
            ):
                assert set(new.files) == set(old.files)
                for k in new:
                    assert np.array_equal(new[k], old[k]), k
                fields = len(new.files)
            with (
                np.load(dest / "score.npz") as new,
                np.load(original / "score.npz") as old,
            ):
                assert not np.array_equal(new["C"], old["C"])
            results.append(
                dict(
                    event=event.name,
                    unchanged_input_fields=fields,
                    modified_C_target=True,
                )
            )
    a.output.write_text(json.dumps(results, indent=2))
    print(results)
