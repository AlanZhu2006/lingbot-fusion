"""Fixed-world Stage 0 ray fusion, measured centroids and nonlinear scan registration."""

import ctypes
from tempfile import TemporaryDirectory
from weakref import WeakSet
from pathlib import Path
import subprocess
import numpy as np
from token_field.stage0_implicit.scalar_field import SharedScalarField, _pack
from token_field.stage0_implicit.return_anchors import ReturnAnchors
from token_field.stage0_lingbot_v2.math_utils import so3_exp
from .assets import CFG, OUT
from .preintegration import log, jlog, skew


def build_cast():
    src = Path(__file__).with_name("first_return.cpp")
    lib = OUT / "first_return.so"
    if not lib.exists() or lib.stat().st_mtime < src.stat().st_mtime:
        OUT.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=OUT) as tmp:
            built = Path(tmp) / lib.name
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O3",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(built),
                ],
                check=True,
            )
            built.replace(lib)
    return lib


class MetricField(SharedScalarField):
    def __init__(self):
        super().__init__(CFG.field_h)
        self.views = WeakSet()
        self.centroids = ReturnAnchors(self)
        self.cast_fn = ctypes.CDLL(str(build_cast())).cast
        p = ctypes.c_void_p
        self.cast_fn.argtypes = [
            ctypes.c_int,
            p,
            p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            p,
            p,
            p,
            p,
            ctypes.c_int,
        ]
        self.cast_fn.restype = None

    def first(self, origin, dirs, refinements=CFG.root_bisections):
        origin = np.ascontiguousarray(origin, dtype=float)
        dirs = np.ascontiguousarray(dirs, dtype=float)
        out = np.full(len(dirs), np.nan)
        if self.num_vertices:
            keys = np.fromiter(self._tiles, np.int64)
            ids = np.fromiter(self._tiles.values(), np.int64)
            slabs = np.array([a.ctypes.data for a in self._slabs], dtype=np.uintp)
            self.cast_fn(
                len(dirs),
                origin.ctypes.data,
                dirs.ctypes.data,
                self.h,
                CFG.near_m,
                CFG.far_m,
                len(keys),
                keys.ctypes.data,
                ids.ctypes.data,
                slabs.ctypes.data,
                out.ctypes.data,
                refinements,
            )
        return out

    def insert(self, y, o):
        if len(y):
            delta = y - o
            rho = np.linalg.norm(delta, axis=1)
            self.integrate_rays(o, delta / rho[:, None], rho)
            self.centroids.add(y)

    def snapshot(self):
        view = PriorField(self)
        self.views.add(view)
        return view

    def _locations(self, keys, create=False):
        for slab, group, addr in super()._locations(keys, create=create):
            if create and self.views:
                # Save only overwritten records, before either fusion or centroid
                # accumulation. All readers of this map version share the copy.
                moments = self.centroids.moments.get(id(slab))
                before = np.zeros((len(addr), 6))
                before[:, :2] = slab[addr]
                if moments is not None:
                    before[:, 2:] = moments[addr]
                record = (keys[group], before)
                for view in self.views:
                    view.journal.append(record)
            yield slab, group, addr


class PriorField(SharedScalarField):
    """Immutable sparse field view for an active scan. Reassociation can
    access any cell, including after another spin has inserted its rays."""

    def __init__(self, field):
        self.h = field.h
        self.field = field
        self.journal = []
        self.keys = np.empty(0, np.int64)
        self.before = np.empty((0, 6))

    def overlay(self, keys):
        if self.journal:
            keys_old = [self.keys] + [k for k, _ in self.journal]
            arrays = [self.before] + [a for _, a in self.journal]
            self.keys, first = np.unique(np.concatenate(keys_old), return_index=True)
            self.before = np.concatenate(arrays)[first]
            self.journal.clear()
        pos = np.searchsorted(self.keys, keys).clip(max=len(self.keys) - 1)
        mask = self.keys[pos] == keys
        return mask, self.before[pos[mask]]

    def _lookup(self, keys):
        val, weight = self.field._lookup(keys)
        if self.journal or len(self.keys):
            mask, old = self.overlay(keys)
            weight[mask] = old[:, 1]
            val[mask] = old[:, 0] / np.maximum(old[:, 1], 1e-12)
        return val, weight

    def centers(self, y):
        centers, ok = self.field.centroids.centers(y)
        if not self.journal and not len(self.keys):
            return centers, ok
        keys = _pack(np.floor(y / self.h).astype(np.int64))
        mask, old = self.overlay(keys)
        all_centers = np.zeros_like(y)
        all_centers[ok] = centers
        ok[mask] = old[:, 5] > 0
        all_centers[mask] = old[:, 2:5] / np.maximum(old[:, 5, None], 1)
        return all_centers[ok], ok


def firing_geometry(a, b, u, q, lever, derivatives=False):
    """Geodesic rotation and linear translation on each adjacent event interval."""
    U = a.R.T @ b.R
    phi = log(U)
    D = so3_exp(u[:, None] * phi)
    R = a.R @ D
    p = (1 - u[:, None]) * a.p + u[:, None] * b.p
    y = np.einsum("nij,nj->ni", R, q) + p
    o = R @ lever + p
    if not derivatives:
        return y, o
    # d Exp(u phi) expressed as right increments. Vectorized right Jacobian.
    W = skew(phi)
    theta = np.linalg.norm(phi)
    x = u * theta
    B = (
        np.eye(3)
        - (0.5 * np.sinc(x / (2 * np.pi)) ** 2 * u)[:, None, None] * W
        + (
            np.where(
                np.abs(x) < 1e-3,
                1 / 6 - x * x / 120,
                (x - np.sin(x)) / np.where(x == 0, 1, x**3),
            )
            * u**2
        )[:, None, None]
        * (W @ W)
    )
    B = (B @ jlog(phi)) * u[:, None, None]
    return y, o, R, D.transpose(0, 2, 1) - B @ U.T, B


def associations(field, y):
    """A measured centroid and prior-field tangent shared by each occupied cell."""
    cells, group = np.unique(
        np.floor(y / field.h).astype(np.int64), axis=0, return_inverse=True
    )
    centers, assigned = field.centers((cells + 0.5) * field.h)
    _, grad, supported, precision = field.eval_value_and_grad(centers)
    norm = np.linalg.norm(grad, axis=1)
    ok = supported & (norm > 0)
    lookup = np.full(len(cells), -1, int)
    lookup[np.flatnonzero(assigned)[ok]] = np.arange(ok.sum())
    group = lookup[group]
    ix = np.flatnonzero(group >= 0)
    group = group[ix]
    cnt = np.bincount(group, minlength=ok.sum())
    variance = field.h**2 / 12 + CFG.range_sd_m**2 * (1 / precision[ok] + 1 / cnt)
    return (
        ix,
        group,
        centers[ok],
        grad[ok] / norm[ok, None],
        1 / (cnt * np.sqrt(variance)),
    )


def cell_sum(values, group, scale):
    if values.ndim == 1:
        return np.bincount(group, weights=values, minlength=len(scale)) * scale
    return np.column_stack([cell_sum(col, group, scale) for col in values.T])


def firing_rows(field, a, b, u, q, lever):
    y, _, R, A, B = firing_geometry(a, b, u, q, lever, True)
    assoc = associations(field, y)
    ix, g, centers, normals, _ = assoc
    n = normals[g]
    rot = np.cross(q[ix], np.einsum("ni,nij->nj", n, R[ix]))
    Ja = np.column_stack([np.einsum("ni,nij->nj", rot, A[ix]), (1 - u[ix, None]) * n])
    Jb = np.column_stack([np.einsum("ni,nij->nj", rot, B[ix]), u[ix, None] * n])
    r = np.sum(n * (y[ix] - centers[g]), axis=1)
    return np.column_stack([Ja, Jb, r]), assoc


def lidar_rows(field, a, b, u, q, lever):
    rows, assoc = firing_rows(field, a, b, u, q, lever)
    return cell_sum(rows, assoc[1], assoc[4]), assoc
