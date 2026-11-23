"""Render physically separate RGB and rotating-beam observations in Habitat (metres)."""

import argparse
import hashlib
import json
from pathlib import Path

import habitat_sim as hs
import magnum as mn
import numpy as np
import quaternion

H, W, FACE = 252, 336, 192
HEIGHT = 1.25
# LiDAR origin in OpenCV camera coordinates, with y downward.
OFFSET = np.array([0.11, -0.16, 0.0])
K = np.array([[W / 2, 0, (W - 1) / 2], [0, W / 2, (H - 1) / 2], [0, 0, 1.0]])
ROLES = ["A0", "A1", "away", "B0", "B1", "C", "D"]


def sensor(name, kind, hw, xyz, yaw=0.0):
    s = hs.CameraSensorSpec()
    s.uuid, s.sensor_type = name, kind
    s.resolution, s.position = list(hw), mn.Vector3(*xyz)
    s.orientation, s.hfov = mn.Vector3(0.0, yaw, 0.0), mn.Deg(90.0)
    return s


def simulator(scene):
    cfg = hs.SimulatorConfiguration()
    cfg.scene_id = str(scene)
    cfg.enable_physics = False
    agent = hs.agent.AgentConfiguration()
    agent.sensor_specifications = [
        sensor("rgb", hs.SensorType.COLOR, (H, W), (0, HEIGHT, 0)),
        sensor("depth", hs.SensorType.DEPTH, (H, W), (0, HEIGHT, 0)),
    ]
    for face in range(4):
        agent.sensor_specifications.append(
            sensor(
                "laser" + str(face),
                hs.SensorType.DEPTH,
                (FACE, FACE),
                (OFFSET[0], HEIGHT - OFFSET[1], -OFFSET[2]),
                -face * np.pi / 2,
            )
        )
    return hs.Simulator(hs.Configuration(cfg, [agent]))


def route(sim, seed):
    pf = sim.pathfinder
    pf.seed(seed)
    for _ in range(400):
        path = hs.ShortestPath()
        path.requested_start = pf.get_random_navigable_point()
        path.requested_end = pf.get_random_navigable_point()
        if pf.find_path(path) and 3.8 < path.geodesic_distance < 11:
            nodes = np.array(path.points)
            if abs(nodes[0, 1] - nodes[-1, 1]) > 0.75:
                continue
            lengths = np.r_[
                0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))
            ]

            def along(d):
                return np.array([np.interp(d, lengths, nodes[:, i]) for i in range(3)])

            direction = along(1.7) - along(0.05)
            if np.linalg.norm(direction[[0, 2]]) < 0.6:
                continue
            yaw = np.arctan2(-direction[0], -direction[2])
            far = path.geodesic_distance - 0.1
            return [
                (along(d), yaw + np.deg2rad(rot))
                for d, rot in [
                    (0.05, -14),
                    (0.35, -6),
                    (far, 180),
                    (1.1, 17),
                    (0.8, 9),
                    (0.55, -23),
                    (far, 155),
                ]
            ]
    raise ValueError("no navigable bounded revisit")


def laser(obs, rng):
    pitch, azi = np.meshgrid(
        np.deg2rad(np.linspace(-17, 17, 16)),
        np.deg2rad(np.arange(0, 360, 0.75)),
        indexing="ij",
    )
    pitch, azi = pitch.ravel(), azi.ravel()
    idx = np.floor((azi + np.pi / 4) / (np.pi / 2)).astype(int) % 4
    delta = (azi - idx * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
    x = np.tan(delta)
    y = -np.tan(pitch) / np.cos(delta)
    u = np.rint((FACE - 1) / 2 + FACE / 2 * x).astype(int).clip(0, FACE - 1)
    v = np.rint((FACE - 1) / 2 + FACE / 2 * y).astype(int).clip(0, FACE - 1)
    z = np.stack([obs["laser" + str(i)] for i in range(4)])[idx, v, u]
    # Face depth is optical-axis z. Convert to beam range before extrinsics.
    distance = z * np.sqrt(1 + x * x + y * y)
    valid = (distance > 0.25) & (distance < 15) & (rng.random(z.shape) > 0.04)
    distance = distance[valid] + rng.normal(0, 0.01, valid.sum())
    dirs = np.stack(
        (np.sin(azi) * np.cos(pitch), -np.sin(pitch), np.cos(azi) * np.cos(pitch)),
        axis=1,
    )[valid]
    return (distance[:, None] * dirs + OFFSET).astype("f4")


def render(sim, scene, split, seed, root):
    dest = root / (split + "_" + scene.name.split(".")[0] + "_" + str(seed))
    if dest.exists():
        raise FileExistsError(dest)
    poses, rgb, dense, scans = [], [], [], {}
    for i, (pos, yaw) in enumerate(route(sim, seed)):
        state = hs.AgentState()
        state.position = pos
        state.rotation = quaternion.from_rotation_vector([0, yaw, 0])
        sim.get_agent(0).set_state(state)
        obs = sim.get_sensor_observations()
        pose = np.eye(4)
        pose[:3, :3] = quaternion.as_rotation_matrix(state.rotation) @ np.diag(
            [1, -1, -1]
        )
        pose[:3, 3] = pos + [0, HEIGHT, 0]
        poses.append(pose)
        rgb.append(obs["rgb"][..., :3])
        dense.append(obs["depth"])
        scans["scan_" + str(i)] = laser(obs, np.random.default_rng(seed * 10 + i))
    dest.mkdir()
    np.savez_compressed(
        dest / "observations.npz", rgb=np.array(rgb), K=K, poses=poses, **scans
    )
    np.savez_compressed(dest / "reference.npz", depth=np.array(dense, dtype="float16"))
    (dest / "event.json").write_text(
        json.dumps(
            dict(
                scene=scene.name,
                split=split,
                roles=ROLES,
                seed=seed,
                pose_source="simulator oracle",
                beam_model="16x480, 360 deg",
                lidar_origin_cv=OFFSET.tolist(),
                scene_path=str(scene),
            ),
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mp3d", type=Path, required=True)
    p.add_argument("--hm3d-val", type=Path)
    p.add_argument("--hm3d-fallback", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--episodes", type=int, default=2)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scenes = sorted(
        args.mp3d.glob("*.glb"), key=lambda x: hashlib.sha256(x.name.encode()).digest()
    )
    if len(scenes) < 10:
        raise ValueError("expected ten distinct MP3D buildings")
    jobs = list(zip(scenes[:10], ["train"] * 5 + ["dev"] * 2 + ["test"] * 3))
    if args.hm3d_val:
        for item in sorted(args.hm3d_val.glob("*/*.basis.glb")):
            source = (
                item
                if item.is_file()
                else (args.hm3d_fallback / item.name if args.hm3d_fallback else item)
            )
            if not source.is_file():
                raise FileNotFoundError(source)
            jobs.append((source, "hmtest"))
    for i, (scene, split) in enumerate(jobs):
        missing = []
        for j in range(args.episodes):
            seed = 31000 + 10 * i + j
            path = args.output / (
                split + "_" + scene.name.split(".")[0] + "_" + str(seed)
            )
            if path.exists():
                meta = json.loads((path / "event.json").read_text())
                if (
                    meta["scene"] != scene.name
                    or meta["seed"] != seed
                    or not all(
                        (path / f).is_file()
                        for f in ["observations.npz", "reference.npz"]
                    )
                ):
                    raise ValueError(f"incomplete or conflicting event {path}")
            else:
                missing.append(seed)
        if not missing:
            continue
        sim = simulator(scene)
        try:
            for seed in missing:
                render(sim, scene, split, seed, args.output)
                print(split, scene.name, seed, flush=True)
        finally:
            sim.close()


if __name__ == "__main__":
    main()
