"""Aggregate scene-macro paired results. Each experimental writer uses its own dev-selected fit."""

import argparse
import json
import statistics as st
from pathlib import Path


def avg(values):
    finite = [v for v in values if v is not None]
    return st.mean(finite) if finite else None


def summarize(root, out):
    fits = {}
    for folder in sorted(root.glob("fit-*")):
        result = folder / "results.json"
        if not result.is_file():
            continue
        obj = json.loads(result.read_text())
        name = folder.name.removeprefix("fit-")
        if name.startswith("native-"):
            fits[name] = {v["event"]: v for v in obj["events"]}
            continue
        fits[name] = {v["event"]: v for v in obj["events"] if v["arm"] == name}
        if name == "lidar":
            for arm in ("explicit", "explicit-flow", "prior", "points"):
                fits[arm] = {v["event"]: v for v in obj["events"] if v["arm"] == arm}
        if name == "teacher":
            fits["explicit-teacher"] = {
                v["event"]: v for v in obj["events"] if v["arm"] == "explicit-teacher"
            }
    if "explicit" not in fits:
        raise ValueError("Missing measured surfel comparison")
    summary = {}
    for split in ("dev", "test", "hmtest"):
        by_arm = {}
        for name, data in fits.items():
            modality = name.removeprefix("native-").removeprefix("explicit-")
            reference = (
                "explicit-" + modality
                if modality in ("flow", "teacher")
                else "explicit"
            )
            base = fits[reference]
            occurrences = [k for k in data if k.startswith(split + "_")]
            scenes = sorted({k.split("_")[1] for k in occurrences})
            if not occurrences:
                continue
            per_scene = {}
            for scene in scenes:
                ids = [k for k in occurrences if k.split("_")[1] == scene]
                item = {}
                for metric in (
                    "C_mae_m",
                    "C_sparse_mae_m",
                    "C_sparse_addressed_mae_m",
                    "C_sparse_unaddressed_mae_m",
                    "D_mae_m",
                ):
                    item[metric] = avg(data[k][metric] for k in ids)
                    item[metric + "_delta"] = avg(
                        data[k][metric] - base[k][metric]
                        for k in ids
                        if data[k][metric] is not None and base[k][metric] is not None
                    )
                per_scene[scene] = item
            matched = [
                k
                for k in occurrences
                if data[k]["localization"] and base[k]["localization"]
            ]
            by_arm[name] = dict(
                reference=reference,
                events=len(occurrences),
                buildings=len(scenes),
                accepted=sum(data[k]["accepted"] for k in occurrences),
                per_building=per_scene,
                scene_macro={
                    m: avg(v[m] for v in per_scene.values())
                    for m in next(iter(per_scene.values()))
                },
                pnp_success=sum(
                    data[k]["localization"] is not None for k in occurrences
                ),
                pnp_common=len(matched),
                paired_translation_delta_m=avg(
                    data[k]["localization"]["translation_m"]
                    - base[k]["localization"]["translation_m"]
                    for k in matched
                ),
                paired_rotation_delta_deg=avg(
                    data[k]["localization"]["rotation_deg"]
                    - base[k]["localization"]["rotation_deg"]
                    for k in matched
                ),
            )
        summary[split] = by_arm
    out.write_text(json.dumps(summary, indent=2, allow_nan=False))
    for split in ("test", "hmtest"):
        print(
            split,
            [
                (k, round(v["scene_macro"]["C_mae_m"], 4))
                for k, v in summary[split].items()
            ],
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summarize(args.root, args.output)
