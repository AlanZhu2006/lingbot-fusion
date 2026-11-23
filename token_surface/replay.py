"""Causal, PIN-free slow backend. Solve against past map, then commit the new keyframe."""

import argparse
import fcntl
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "late_loop"), str(ROOT / "history_write"), str(ROOT)]
from visits import Route, K  # noqa: E402
from stream import load_model, depth, forward, BLOCK  # noqa: E402
from source_token import SourceTokens, TokenEditor  # noqa: E402
from observations import Address, BMeasurements  # noqa: E402
from prepare import front_samples, world  # noqa: E402
from fit import fit  # noqa: E402
from registration import Surface, register  # noqa: E402

ARMS = {
    "rgb": ("frozen", ("rgb",)),
    "lidar": ("frozen", ("lidar",)),
    "joint": ("frozen", ("rgb", "lidar")),
    "shared8": ("shared8", ("rgb", "lidar")),
    "local8": ("local8", ("rgb", "lidar")),
}


def image_input(rgb):
    return torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2)[None].float() / 255


def checksum(z):
    return hashlib.sha256(np.ascontiguousarray(z).tobytes()).hexdigest()


@torch.no_grad()
def materialize(model, layers, rgb, scale, scan, i, file):
    encoded = np.stack([x[0, 0].half().numpy() for x in layers])
    np.savez(file, tokens=encoded, rgb=rgb, K=K, scale=scale, scan=scan, frame=i)
    return restore(model, file)


@torch.no_grad()
def restore(model, file):
    with np.load(file) as data:
        layers = [torch.from_numpy(x)[None, None].float() for x in data["tokens"]]
        z = depth(model, layers, image_input([data["rgb"]]))[0].numpy() * float(
            data["scale"]
        )
        surf = Surface.decode(int(data["frame"]), z, data["scan"], data["K"])
        return surf, checksum(z)


class Context:
    def __init__(self, model, route, first):
        self.model = model
        self.start = first
        self.src = SourceTokens()
        model.clean_kv_cache()
        self.da = self.src.capture(
            model, image_input([route.image(0, j) for j in (first, first + 1)])
        )
        ratios = []
        for n, z in enumerate(self.da):
            xy, meas = front_samples(route.scan(0, first + n), K, z.shape)
            ok = (meas > 0.8) & (meas < 25)
            ratios.extend(meas[ok] / z.numpy()[xy[ok, 1], xy[ok, 0]])
        self.scale = float(np.median(ratios))
        assert 0 < self.scale < 100
        self.cache = {"frozen": dict(model.aggregator.kv_cache)}
        self.alias = {"frozen": "frozen", "shared8": "frozen", "local8": "frozen"}

    def step(self, cache, inp, count):
        a = self.model.aggregator
        a.kv_cache = dict(cache)
        a.total_frames_processed = count
        b, z = forward(self.model, inp, True)
        return b, z, dict(a.kv_cache)

    def update(self, arm, b, z, route, poses):
        j = self.start
        frames = [route.image(0, k) for k in range(j, j + 5)]
        scans = [route.scan(0, k) for k in (j, j + 1, j + 4)]
        measure = BMeasurements(frames, K, poses, scans[-1], self.scale)
        if not all(x[-1].any() and (~x[-1]).any() for x in measure.pairs):
            raise ValueError("insufficient training/validation RGB rays")
        addr = Address(
            np.concatenate([world(s, T) for s, T in zip(scans[:2], poses[:2])]),
            poses[0],
        )
        ids = torch.stack(
            [addr.patches(d * self.scale, K, T) for d, T in zip(self.da, poses)]
        )
        bi = addr.patches(z * self.scale, K, poses[-1])
        n = addr.count
        if not (ids < n).any():
            raise ValueError("no supported historical patch")
        if arm == "shared8":
            ids, bi, n = (ids == n).long(), (bi == n).long(), 1
        editor = TokenEditor("history", b, ids, bi, n)
        editor.source = self.src
        code, basis, rec = fit(editor, b, measure)
        deltas = editor.routed(code, basis, ids)
        cache = {**b.before, **self.src.project(b.before, deltas)}
        return (
            cache,
            rec,
            dict(
                code=code.numpy(), basis=basis.numpy(), cells=ids.numpy(), block=BLOCK
            ),
        )

    @torch.no_grad()
    def anchor_layers(self, route, params):
        """Re-decode the original anchor with the identical bidirectional prefix."""
        images = image_input([route.image(0, self.start + k) for k in range(2)])
        self.model.clean_kv_cache()

        def edit(module, args):
            original = args[0]
            assert torch.equal(original, self.src.tokens), (
                "Anchor prefix replay mismatch"
            )
            if params is None:
                return None
            u = torch.from_numpy(params["code"])
            u = torch.nn.functional.pad(u, (0, 0, 0, 1))
            delta = u[torch.from_numpy(params["cells"])] @ torch.from_numpy(
                params["basis"]
            )
            shaped = original.reshape(1, 2, -1, original.shape[-1]).clone()
            shaped[:, :, self.src.offset :] += delta
            return (shaped.reshape_as(original),)

        hook = self.src.attn.qkv.register_forward_pre_hook(edit)
        try:
            layers, _ = self.model._aggregate_features(
                images, num_frame_for_scale=2, num_frame_per_block=2
            )
        finally:
            hook.remove()
        return [x[:, :1] for x in layers]


def replay(out, limit):
    token_dir = out / "maps"
    token_dir.mkdir(exist_ok=True)
    torch.set_num_threads(8)
    model = load_model()
    route = Route()
    fast = route.cw[0]
    end = len(fast) if limit is None else min(limit, len(fast))
    if end < 7:
        raise ValueError("at least seven synchronized frames are required")
    poses = {arm: [fast[0], fast[1]] for arm in ARMS}
    maps = {name: deque(maxlen=3) for name in ("frozen", "shared8", "local8")}
    checkpoint = out / "window.npz"
    rows = []
    elapsed = 0.0
    start = 2
    attempt = len(list(out.glob("journal-*.jsonl")))
    prefix = f"r{attempt}-"
    if checkpoint.exists():
        with np.load(checkpoint) as saved:
            assert int(saved["end"]) == end
            start = int(saved["start"])
            rows = json.loads(str(saved["rows"]))
            poses = {arm: list(saved[arm]) for arm in ARMS}
            elapsed = float(saved["seconds"])
        for base, history in maps.items():
            versions = {}
            for row in rows:
                if entry := row.get("revisions", {}).get(base):
                    versions[entry["frame"]] = entry
                if entry := row["maps"].get(base):
                    versions[row["frame"]] = entry
            for j in sorted(versions)[-3:]:
                s, h = restore(model, token_dir / versions[j]["file"])
                assert h == versions[j]["depth_sha"]
                history.append(s)
    started = time.monotonic()
    with (out / f"journal-{attempt}.jsonl").open("x", buffering=1) as log:
        for i in range(start, end):
            scan = route.scan(0, i)
            rgb = route.image(0, i)
            inp = image_input([rgb])
            row = dict(
                frame=i, time=float(route.times[0, i]), read={}, writes={}, maps={}
            )
            inc = np.linalg.inv(fast[i - 1]) @ fast[i]
            for arm, (base, modalities) in ARMS.items():
                prior = poses[arm][-1] @ inc
                pose, r = register(
                    route, i, K, maps[base], poses[arm], prior, scan, modalities
                )
                poses[arm].append(pose)
                row["read"][arm] = r
            if (i - 2) % 16 == 0:
                ctx = Context(model, route, i - 2)
            count = i - ctx.start
            before = ctx.cache
            steps = {key: ctx.step(val, inp, count) for key, val in before.items()}
            b, z, _ = steps["frozen"]
            if count == 4:
                writes = {}
                for arm in ("shared8", "local8"):
                    try:
                        cache, rec, params = ctx.update(
                            arm, b, z, route, poses[arm][-5:]
                        )
                    except (AssertionError, ValueError) as exc:
                        if str(exc) and not any(
                            w in str(exc)
                            for w in ("insufficient", "Empty RGB", "no supported")
                        ):
                            raise
                        row["writes"][arm] = dict(
                            chosen=0, reason="insufficient supported observations"
                        )
                        continue
                    row["writes"][arm] = rec
                    if rec["chosen"]:
                        writes[arm] = params
                        steps[arm] = ctx.step(cache, inp, count)
                        ctx.alias[arm] = arm
                        np.savez(
                            token_dir / f"{prefix}write-{arm}-{i:04}.npz", **params
                        )
                    del cache
                revised = {}
                row["revisions"] = {}
                j = ctx.start
                for base, key in ctx.alias.items():
                    if key not in revised:
                        file = token_dir / f"{prefix}{key}-{j:04}-at-{i:04}.npz"
                        layers = ctx.anchor_layers(route, writes.get(key))
                        surf, digest = materialize(
                            model,
                            layers,
                            route.image(0, j),
                            ctx.scale,
                            route.scan(0, j),
                            j,
                            file,
                        )
                        revised[key] = (
                            surf,
                            dict(frame=j, file=file.name, depth_sha=digest),
                        )
                    surf, entry = revised[key]
                    past = {s.frame: s for s in maps[base]}
                    past[j] = surf
                    maps[base] = deque([past[f] for f in sorted(past)], maxlen=3)
                    row["revisions"][base] = entry
            ctx.cache = {k: v[2] for k, v in steps.items()}
            if i % 2 == 0:
                surfaces = {}
                for base, key in ctx.alias.items():
                    if key not in surfaces:
                        file = token_dir / f"{prefix}{key}-{i:04}.npz"
                        surfaces[key] = materialize(
                            model, steps[key][0].layers, rgb, ctx.scale, scan, i, file
                        )
                    surf, digest = surfaces[key]
                    maps[base].append(surf)
                    row["maps"][base] = dict(
                        file=f"{prefix}{key}-{i:04}.npz",
                        depth_sha=digest,
                        supported=int(surf.valid.sum()),
                    )
            # KV tensors from the previous step can be released before allocating the next window.
            del steps, before, b, z
            log.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if (i - 1) % 16 == 0:
                tmp = out / "window.next.npz"
                np.savez_compressed(
                    tmp,
                    start=i + 1,
                    end=end,
                    seconds=elapsed + time.monotonic() - started,
                    rows=json.dumps(rows, allow_nan=False),
                    **poses,
                )
                tmp.replace(checkpoint)
            if i % 8 == 0 or i == end - 1:
                print(i, round(time.monotonic() - started, 1), flush=True)
    (out / "frames.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    )
    np.savez_compressed(
        out / "tracks.npz", time=route.times[0, :end], fast=fast[:end], **poses
    )
    # Re-open an old latent map after leaving its context and check the decoder bit for bit.
    first = json.loads((out / "frames.jsonl").read_text().splitlines()[0])["maps"][
        "frozen"
    ]
    _, h = restore(model, token_dir / first["file"])
    assert h == first["depth_sha"]
    (out / "receipt.json").write_text(
        json.dumps(
            dict(
                frames=end,
                first_scored=3,
                old_latent_redecoded=True,
                seconds=elapsed + time.monotonic() - started,
                block=BLOCK,
                window=16,
                map_stride=2,
                archive="four FP16 DPT input token levels + RGB + metric scale + historical LiDAR support; FP32 decoder",
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--limit", type=int)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".replay.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (a.out / "receipt.json").exists():
            raise SystemExit("Completed run already exists")
        replay(a.out, a.limit)
