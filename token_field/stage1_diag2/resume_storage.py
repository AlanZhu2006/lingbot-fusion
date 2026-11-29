"""Losslessly page cold map slabs for the high-return D8 replays."""
from collections import OrderedDict
from pathlib import Path
import tempfile
import zlib
import numpy as np

from token_field.stage0_implicit.scalar_field import _pack
from token_field.stage1_diag import field, replay

SLAB_ROWS = 128 * 512
TILE_MASK = np.int64(~((7 << 40) | (7 << 20) | 7))


class Slabs:
    """Keep hot arrays in the frozen layout, including the anchors keyed by object ID."""

    def __init__(self, anchors, directory, capacity=2048):
        self.anchors = anchors
        self.capacity = capacity
        self.directory = Path(directory)
        self.live = OrderedDict()
        self.length = 0
        self.evictions = 0
        self.loads = 0

    def __len__(self):
        return self.length

    def _evict(self):
        if len(self.live) < self.capacity:
            return
        index, slab = self.live.popitem(last=False)
        moments = self.anchors.moments.pop(id(slab), None)
        with (self.directory / str(index)).open("wb") as stream:
            encoder = zlib.compressobj(level=1)
            stream.write(encoder.compress(memoryview(slab)))
            if moments is not None:
                stream.write(encoder.compress(memoryview(moments)))
            stream.write(encoder.flush())
        self.evictions += 1

    def append(self, slab):
        assert slab.shape == (SLAB_ROWS, 2) and slab.dtype == np.float64
        self._evict()
        self.live[self.length] = slab
        self.length += 1

    def __getitem__(self, index):
        if index in self.live:
            self.live.move_to_end(index)
            return self.live[index]
        if not 0 <= index < self.length:
            raise IndexError(index)
        self._evict()
        raw = zlib.decompress((self.directory / str(index)).read_bytes())
        data = np.frombuffer(raw, dtype=np.float64)
        n = SLAB_ROWS * 2
        assert len(data) in (n, 3*n)
        slab = data[:n].reshape(SLAB_ROWS, 2).copy()
        if len(data) != n:
            self.anchors.moments[id(slab)] = data[n:].reshape(SLAB_ROWS, 4).copy()
        self.live[index] = slab
        self.loads += 1
        return slab


class PagedField(field.MetricField):
    def __init__(self, directory, capacity):
        super().__init__()
        self._slabs = Slabs(self.centroids, directory, capacity)

    def first(self, origin, dirs, refinements=field.CFG.root_bisections):
        # The frozen native caster takes a table of C pointers. Give it a compact
        # byte-exact copy of the tiles reachable by these rays, including all
        # trilinear corners, march endpoints and every bisection in between.
        origin = np.ascontiguousarray(origin, dtype=float)
        dirs = np.ascontiguousarray(dirs, dtype=float)
        out = np.full(len(dirs), np.nan)
        if not len(dirs) or not self.num_vertices:
            return out
        ends = origin + (field.CFG.far_m + self.h) * dirs
        low = np.floor(np.minimum(origin, ends.min(axis=0))/self.h).astype(np.int64) - 2
        high = np.ceil(np.maximum(origin, ends.max(axis=0))/self.h).astype(np.int64) + 2
        axes = [np.arange(a//8, b//8+1, dtype=np.int64)*8 for a,b in zip(low,high)]
        candidates = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        keys = np.unique(_pack(candidates) & TILE_MASK)
        ids = np.fromiter((self._tiles.get(k, -1) for k in keys.tolist()), dtype=np.int64)
        found = ids >= 0
        keys, ids = keys[found], ids[found]
        if not len(keys):
            return out
        order = np.argsort(ids, kind="stable")
        keys, ids = keys[order], ids[order]
        nslabs = (len(ids)+127)//128
        buffer = np.empty((nslabs, 128, 512, 2), dtype=np.float64)
        tiles = buffer.reshape(-1, 512, 2)
        srcslabs = ids//128
        bounds = np.r_[0, np.flatnonzero(np.diff(srcslabs))+1, len(ids)]
        for left, right in zip(bounds[:-1], bounds[1:]):
            src = self._slabs[srcslabs[left]].reshape(128, 512, 2)
            tiles[left:right] = src[ids[left:right]%128]
        destids = np.arange(len(keys), dtype=np.int64)
        pointers = np.array([slab.ctypes.data for slab in buffer], dtype=np.uintp)
        self.cast_fn(len(dirs), origin.ctypes.data, dirs.ctypes.data, self.h,
                     field.CFG.near_m, field.CFG.far_m, len(keys), keys.ctypes.data,
                     destids.ctypes.data, pointers.ctypes.data, out.ctypes.data, refinements)
        return out


def install(output, capacity=2048):
    scratch = tempfile.TemporaryDirectory(prefix="slabs-", dir=output)
    replay.MetricField = lambda: PagedField(scratch.name, capacity)
    return scratch


def verify(directory):
    """Exercise eviction, reload, rewritten slabs, anchors and finite native ray roots."""
    with tempfile.TemporaryDirectory(prefix="storage-check-", dir=directory) as scratch:
        ref, actual = field.MetricField(), PagedField(scratch, 2)
        origin = np.array([0.01, 0.02, -0.13])
        yz = np.array(np.meshgrid(np.arange(-2.,2.,0.08),np.arange(-2.,2.,0.08))).reshape(2,-1).T
        wall = np.column_stack([np.full(len(yz), 5.06), yz])
        dirs = (wall-origin)[::31]
        dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
        refs = []
        for offset in [0., 200., -200., 0., 200., 0.]:
            for target in [ref, actual]:
                target.insert(wall+offset, np.broadcast_to(origin+offset,wall.shape))
                # Add far-apart vertices to span many slabs at a tiny cache capacity.
                far = np.column_stack([np.arange(384)*1.7+offset, np.full(384,15.15), np.full(384,12.25)])
                target._scatter_update(far, np.linspace(-.1,.2,len(far)), np.ones(len(far)))
            if not refs:
                refs = [obj.snapshot() for obj in (ref,actual)]
        hits = 0
        for offset in [0., 200., -200., 1000.]:
            for bisections in [0,3,8]:
                x, y = [obj.first(origin+offset,dirs,bisections) for obj in (ref,actual)]
                assert x.tobytes()==y.tobytes()
                hits += int(np.isfinite(x).sum())
            x, y = [obj.eval_value_and_grad(wall+offset) for obj in (ref,actual)]
            assert all(a.tobytes()==b.tobytes() for a,b in zip(x,y))
            x, y = [obj.centers(wall+offset) for obj in refs]
            assert all(a.tobytes()==b.tobytes() for a,b in zip(x,y))
        slabs = actual._slabs
        assert hits and slabs.evictions and slabs.loads and ref._tiles==actual._tiles
        assert ref.num_vertices==actual.num_vertices
        anchor_slabs = 0
        for i, a in enumerate(ref._slabs):
            b = slabs[i]
            assert a.tobytes()==b.tobytes()
            x = ref.centroids.moments.get(id(a))
            y = actual.centroids.moments.get(id(b))
            assert (x is None) == (y is None)
            if x is not None:
                assert x.tobytes()==y.tobytes()
                anchor_slabs += 1
        assert anchor_slabs
        return dict(passed=True,slabs=len(slabs),anchor_slabs=anchor_slabs,finite_ray_roots=hits,
                    evictions=slabs.evictions,restorations=slabs.loads,vertices=actual.num_vertices)


def verify_large_coordinates(directory):
    """Match the actual compiled caster even where the frozen packed keys alias."""
    centers = np.array([[0.,0.,0.], [340000.,0.,0.],[-205000.,0.,0.],
                        [-120000.,150000.,160000.], [150000.,-120000.,-160000.]])
    with tempfile.TemporaryDirectory(prefix="range-check-",dir=directory) as root:
        fields = (field.MetricField(), PagedField(root,2))
        yz = np.array(np.meshgrid(np.arange(-1.,1.,.05),np.arange(-1.,1.,.05))).reshape(2,-1).T
        wall = np.column_stack((np.full(len(yz),4.13),yz))
        dirs = wall[::23].copy()
        dirs /= np.linalg.norm(dirs,axis=1,keepdims=True)
        for origin in centers:
            for target in fields:
                target.insert(wall+origin,np.broadcast_to(origin,wall.shape))
        finite = []
        for origin in centers:
            a,b = [target.first(origin,dirs) for target in fields]
            assert a.tobytes()==b.tobytes()
            finite.append(int(np.isfinite(a).sum()))
        assert finite[0]>0 and sum(finite[1:])>0
        return dict(passed=True,translations_m=centers.tolist(),rays_per_origin=len(dirs),
                    finite_roots_per_origin=finite,comparison="native float64 bytes including NaNs")
