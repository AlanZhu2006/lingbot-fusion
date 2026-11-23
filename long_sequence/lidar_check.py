"""Independent delayed laser verification and a classical registration control on the same visual loops."""

import json
import sys
from pathlib import Path
import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from poses import matrices

root = Path(sys.argv[1])
fast = np.loadtxt(root / "fast/poses.txt")
wl = matrices(fast)
files = sorted((root / "rate10/fast/deskew").glob("*.bin"))
assert len(files) == len(fast) and np.array_equal(
    [int(x.stem) for x in files], fast[:, -1].astype(int)
)
registration = o3d.pipelines.registration
full = json.loads((root / "visual.json").read_text())
sparse = json.loads((root / "sparse/visual.json").read_text())


def scan(index, wc):
    cloud = np.fromfile(files[index], dtype="<f4").reshape(-1, 4)[:, :3]
    norm = np.linalg.norm(cloud, axis=1)
    cloud = cloud[(norm > 1.5) & (norm < 35)]
    T = np.linalg.inv(wc) @ wl[index]
    pc = o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(cloud @ T[:3, :3].T + T[:3, 3])
    )
    pc = pc.voxel_down_sample(0.25)
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.75, max_nn=24))
    return pc


results = []
for e, f in zip(full, sparse, strict=True):
    assert e["name"] == f["name"]
    times = np.asarray(e["times"])
    pose = np.load(root / "events" / e["name"] / "observations.npz")["poses"]
    # Reserve first later scan and exclude every source scan that the primary slow model could see.
    support_frames = set(5 * np.asarray(e["nodes"])[[0, 1, 3, 4]])
    ids = np.searchsorted(fast[:, 0], times[[0, 5]], side="right")
    for a in range(2):
        while ids[a] in support_frames:
            ids[a] += 1
    pa, pc = scan(ids[0], pose[0]), scan(ids[1], pose[5])
    xyz = np.asarray(pc.points)
    ref = np.asarray(pa.points)
    normals = np.asarray(pa.normals)
    tree = cKDTree(ref)
    init = np.linalg.inv(pose[0]) @ pose[5]
    reg = registration.registration_generalized_icp(
        pc,
        pa,
        0.65,
        init,
        registration.TransformationEstimationForGeneralizedICP(),
        registration.ICPConvergenceCriteria(max_iteration=40),
    )

    def check(T):
        y = xyz @ T[:3, :3].T + T[:3, 3]
        dist, idx = tree.query(y)
        # Same bounded objective and point set for all proposals, including non-overlapping returns.
        residual = np.abs(((y - ref[idx]) * normals[idx]).sum(1))
        residual = np.where(dist < 0.65, np.minimum(residual, 0.20), 0.20)
        return float(residual.mean())

    y = xyz @ reg.transformation[:3, :3].T + reg.transformation[:3, 3]
    dist, near = tree.query(y)
    good = dist < 0.35
    normal = normals[near[good]]
    eigen = np.linalg.eigvalsh(normal.T @ normal / max(1, len(normal)))
    item = dict(
        name=e["name"],
        GICP=reg.transformation.tolist(),
        fitness=reg.fitness,
        rmse=reg.inlier_rmse,
        lidar_overlap=float(good.mean()),
        translation_normal_eigenvalues=eigen.tolist(),
        delay_s=(fast[ids, 0] - times[[0, 5]]).tolist(),
        fast=check(init),
        gicp=check(reg.transformation),
    )
    for label, event in (("full", e), ("sparse", f)):
        if not event["accepted"]:
            continue
        methods = {
            k: check(np.asarray(event["factors"][k])) for k in ("shared", "token")
        }
        methods["select"] = bool(
            methods["shared"] - methods["token"] > 0.002 and good.mean() > 0.45
        )
        item[label] = methods
    results.append(item)
(root / "lidar_check.json").write_text(json.dumps(results, indent=2))
