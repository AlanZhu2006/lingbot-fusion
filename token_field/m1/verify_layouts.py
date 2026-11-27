"""Small deterministic layout fixtures exercise train/eval entry points without Torch storage."""

import cv2
import numpy as np
import torch

from .datasets import LAYOUT, MetricDataset, discover, observed, prepare
from .pack_oq01_m1 import OUT


def write_fixture(root):
    w, h = 42, 28
    K = np.array([[24.0, 0, 20.5], [0, 23.0, 13.5], [0, 0, 1.0]], "f4")
    n = 10
    t = np.arange(n) * 0.1
    poses = np.tile(np.eye(4), (n, 1, 1))
    poses[:, 0, 3] = 0.04 * np.arange(n) + 0.05 * t**2
    v, u = np.indices((h, w))
    z = (3.0 + u / 200.0 + v / 200.0).astype("f4")
    for dom, scenes in [
        ("tartan", ["House", "OldTownSummer", "NordicHarbor", "Office"]),
        ("vkitti", ["Scene01", "Scene20"]),
        ("arkit", ["Training", "Test"]),
        ("tum", ["rgbd_dataset_freiburg3_fixture_" + str(i) for i in range(8)]),
    ]:
        for scene in scenes:
            d = root / LAYOUT[dom] / scene
            if dom == "tartan":
                d = d.with_name(scene + "__omni__P0000__lcam_front")
            elif dom == "arkit":
                d = d / ("111" if scene == "Training" else "222")
            elif dom == "vkitti":
                d = d / "clone/Camera_0"
            for path in {
                "tartan": ["images", "masks", "depths", "cameras"],
                "vkitti": [""],
                "arkit": ["vga_wide", "lowres_depth"],
                "tum": ["rgb", "depth"],
            }[dom]:
                (d / path).mkdir(parents=True, exist_ok=True)
            names = []
            for j in range(n):
                img = np.stack(
                    ((u * 7 + j) % 255, (v * 8 + j) % 255, (u * v + j * 3) % 255), -1
                ).astype("u1")
                name = f"{j:05d}"
                if dom == "tartan":
                    cv2.imwrite(str(d / "images" / (name + ".jpg")), img)
                    np.save(d / "depths" / (name + ".npy"), z)
                    np.save(d / "masks" / (name + ".npy"), z < 0)
                    np.savez(
                        d / "cameras" / (name + ".npz"), camera_intrinsics=K, camera_pose=poses[j]
                    )
                elif dom == "vkitti":
                    cv2.imwrite(str(d / (name + "_rgb.jpg")), img)
                    cv2.imwrite(str(d / (name + "_depth.png")), (z * 100).astype("u2"))
                    np.savez(d / (name + "_cam.npz"), camera_intrinsics=K, camera_pose=poses[j])
                elif dom == "arkit":
                    name = f"{d.name}_{t[j]:.3f}"
                    names.append(name + ".png")
                    cv2.imwrite(str(d / "vga_wide" / (name + ".jpg")), img)
                    cv2.imwrite(str(d / "lowres_depth" / (name + ".png")), (z * 1000).astype("u2"))
                else:
                    cv2.imwrite(str(d / "rgb" / (name + ".png")), img)
                    cv2.imwrite(str(d / "depth" / (name + ".png")), (z * 5000).astype("u2"))
            if dom == "arkit":
                np.savez(
                    d / "new_scene_metadata.npz",
                    images=names,
                    trajectories=poses,
                    intrinsics=np.tile([w, h, 24.0, 23.0, 20.5, 13.5], (n, 1)),
                )
            if dom == "tum":
                for kind in ("rgb", "depth"):
                    (d / (kind + ".txt")).write_text(
                        "".join(f"{ts:.3f} {kind}/{j:05d}.png\n" for j, ts in enumerate(t))
                    )
                np.savetxt(
                    d / "groundtruth.txt", np.c_[t, poses[:, :3, 3], np.tile([0, 0, 0, 1], (n, 1))]
                )


def check_layouts(root):
    train, val = (discover(root, s) for s in ("train", "val"))
    assert not ({(s.domain, s.scene) for s in train} & {(s.domain, s.scene) for s in val})
    for seq in train + val:
        c = prepare(seq, [1, 4, 8], (42, 28))
        assert c["native"].shape == (8, 4, 4) and np.all(np.diff(c["times"]) > 0)
        assert (c["depth"] > 0).all()
    ds = MetricDataset(root, clip_len=3, size=(42, 28), twin_prob=1.0, rgb_only_prob=0.0)
    clip = prepare(train[0], np.arange(10), (42, 28))
    aligned = observed(clip, 16, True, True, None, 1701)
    outage = observed(clip, 16, True, True, slice(2, 8), 1701)
    for key in ("imu_valid", "imu_dt", "imu_rotvec", "imu_acc_p", "imu_acc_v"):
        assert torch.equal(getattr(aligned, key), getattr(outage, key))
    for key in ("sparse_depth", "lidar_valid", "u_ref", "valid_frac"):
        assert getattr(outage, key)[:, 2:8].count_nonzero() == 0
    for i in range(3):
        s = ds[i]
        assert torch.equal(s["packet"].imu_dt, s["twin"].imu_dt)
        assert torch.equal(ds[i]["packet"].sparse_depth, s["packet"].sparse_depth)
    return dict(
        train_streams=len(train),
        val_streams=len(val),
        tum_streams=len(discover(root, "val", ("tum",))),
        clock_exact=True,
    )


if __name__ == "__main__":
    import os

    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not torch.cuda.is_initialized()
    root = OUT / "layout-fixture"
    write_fixture(root)
    print(check_layouts(root))
