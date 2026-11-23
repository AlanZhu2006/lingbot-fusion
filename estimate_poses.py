"""Build a second episode view without simulator poses in deployment inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from prepare import front_samples


def cloud(points):
    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(points.astype("float64"))
    return out


def refine(source, target, initial):
    t = initial.copy()
    reg = o3d.pipelines.registration
    base = cloud(source)
    destination = cloud(target)
    for voxel, threshold in ((0.15, 0.65), (0.08, 0.26), (0.06, 0.16)):
        src = base.voxel_down_sample(voxel)
        dst = destination.voxel_down_sample(voxel)
        result = reg.registration_generalized_icp(
            src,
            dst,
            threshold,
            t,
            reg.TransformationEstimationForGeneralizedICP(),
            reg.ICPConvergenceCriteria(max_iteration=28),
        )
        t = np.asarray(result.transformation)
    ok = np.isfinite(t).all() and result.fitness > 0.30 and result.inlier_rmse < 0.13
    return (t if ok else initial), dict(
        accepted=bool(ok), fitness=result.fitness, rmse=result.inlier_rmse
    )


def build(root, out, event):
    dest = out / "events" / event.name
    if (dest / "event.json").exists():
        return
    dest.mkdir(parents=True, exist_ok=True)
    with (
        np.load(event / "observations.npz") as obs,
        np.load(root / "features" / (event.name + ".npz")) as prior,
    ):
        K, rgb = obs["K"], obs["rgb"]
        depth = prior["depth"].astype("float32")
        pose = np.tile(np.eye(4), (len(rgb), 1, 1))
        pose[:, :3, :] = prior["c2w"]
        source = {i: obs["scan_" + str(i)] for i in (0, 1, 3, 4)}

        def valid_beams(index):
            pts = source[index]
            return pts[np.arange(len(pts)) % 5 != 0] if index in (3, 4) else pts

        ratio = []
        for i in (0, 1):
            uv, z = front_samples(source[i], K, depth.shape[1:])
            ratio.extend(z / depth[i, uv[:, 1], uv[:, 0]])
        pose[:, :3, 3] *= np.median(ratio)
        visual = np.linalg.inv(pose[0]) @ pose
        # A verified revisit provides a submap association. The geometric fit receives no pose labels.
        estimates = visual.copy()
        mapped = valid_beams(0).copy()
        previous = 0
        decisions = {}
        for i in (1, 3, 4):
            init = estimates[previous] @ np.linalg.inv(visual[previous]) @ visual[i]
            pts = valid_beams(i)
            estimates[i], decisions[str(i)] = refine(pts, mapped, init)
            mapped = np.concatenate(
                (mapped, pts @ estimates[i, :3, :3].T + estimates[i, :3, 3])
            )
            previous = i
        for i in (5, 6):
            estimates[i] = estimates[4] @ np.linalg.inv(visual[4]) @ visual[i]
        # Serialize observations before accessing reference poses or C/D depth.
        np.savez_compressed(
            dest / "observations.npz",
            K=K,
            rgb=rgb,
            poses=estimates,
            **{"scan_" + str(k): v for k, v in source.items()},
        )
        truth = obs["poses"]
    with np.load(event / "reference.npz") as ref:
        np.savez_compressed(dest / "reference.npz", depth=ref["depth"], poses=truth)
    relative = np.linalg.inv(truth[0]) @ truth
    meta = json.loads((event / "event.json").read_text())
    meta.update(
        pose_source="LingBot camera poses with metric LiDAR GICP on A/B only",
        gicp=decisions,
        diagnostics_c_translation_m=float(
            np.linalg.norm(estimates[5, :3, 3] - relative[5, :3, 3])
        ),
    )
    (dest / "event.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    opt = p.parse_args()
    opt.output.mkdir(parents=True, exist_ok=True)
    for name in ("features", "native_tokens"):
        dest = opt.output / name
        if not dest.exists():
            dest.symlink_to((opt.root / name).resolve(), target_is_directory=True)
    for event in sorted((opt.root / "events").iterdir()):
        build(opt.root, opt.output, event)
        print(event.name, flush=True)
