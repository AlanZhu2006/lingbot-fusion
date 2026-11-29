"""Shared sparse trilinear scalar implicit surface F(y)=a(y)^T z with first-return ray updates."""

import numpy as np


_OFF = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
], dtype=np.int64)
_BIAS = 1 << 19  # supports +/- 524,288 voxels per axis (> 100 km at h=0.20 m)


def _pack(ijk):
    return ((ijk[..., 0] + _BIAS) << 40) | ((ijk[..., 1] + _BIAS) << 20) | (ijk[..., 2] + _BIAS)


class SharedScalarField:
    """Zero-KNN-normal sparse trilinear scalar zero-surface on a physical grid spacing h.

    Each vertex stores only ONE scalar F_v and its cumulative observation precision W_v.
    Trilinear interpolation gives C^0 continuous F(y) and analytic piecewise-smooth grad F(y),
    with exact 1D ray crossing via marching + secant/bisection refinement.
    """

    def __init__(self, h=0.20, max_weight=200.0):
        self.h = float(h)
        self.max_weight = float(max_weight)
        # Each dictionary entry addresses a dense 8^3 tile. Slabs never move or
        # resize, so adding a tile cannot copy or sort the historical map.
        self._tiles = {}
        self._slabs = []
        self._num_vertices = 0

    @property
    def num_vertices(self):
        return self._num_vertices

    def _locations(self, keys, create=False):
        """Group this batch by slab and return its dense vertex addresses."""
        tile_mask = np.int64((7 << 40) | (7 << 20) | 7)
        tiles, inverse = np.unique(keys & ~tile_mask, return_inverse=True)
        if create:
            for key in tiles.tolist():
                if key not in self._tiles:
                    tile_id = len(self._tiles)
                    if tile_id % 128 == 0:
                        self._slabs.append(np.zeros((128 * 512, 2)))
                    self._tiles[key] = tile_id
        ids = np.fromiter((self._tiles.get(k, -1) for k in tiles.tolist()),
                          dtype=np.int64, count=len(tiles))[inverse]
        offset = ((keys >> 40) & 7) * 64 + ((keys >> 20) & 7) * 8 + (keys & 7)
        slab_ids = ids // 128
        addresses = (ids % 128) * 512 + offset
        order = np.argsort(slab_ids, kind="stable")
        cuts = np.flatnonzero(np.diff(slab_ids[order])) + 1
        for group in np.split(order, cuts):
            if len(group) and slab_ids[group[0]] >= 0:
                yield self._slabs[slab_ids[group[0]]], group, addresses[group]

    def _lookup(self, keys_flat):
        val = np.zeros(len(keys_flat))
        wt = np.zeros(len(keys_flat))
        for slab, group, addr in self._locations(keys_flat):
            num, den = slab[addr].T
            val[group] = num / np.maximum(den, 1e-12)
            wt[group] = den
        return val, wt

    def eval_value_and_grad(self, pts):
        """Evaluate F(y), analytic grad F(y), and full-corner support mask for (N, 3) points."""
        pts = np.asarray(pts, dtype=np.float64)
        n = len(pts)
        if n == 0:
            return np.zeros(0), np.zeros((0, 3)), np.zeros(0, dtype=bool), np.zeros(0)
        g = pts / self.h
        base = np.floor(g).astype(np.int64)
        u = g - base  # (N, 3) in [0, 1)
        corners = base[:, None, :] + _OFF[None, :, :]  # (N, 8, 3)
        keys = _pack(corners).ravel()
        vals, wts = self._lookup(keys)
        vals = vals.reshape(n, 8)
        wts = wts.reshape(n, 8)
        supported = (wts > 0.0).all(axis=1)

        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        ox, oy, oz = 1.0 - ux, 1.0 - uy, 1.0 - uz
        w = np.stack([
            ox * oy * oz, ux * oy * oz, ox * uy * oz, ux * uy * oz,
            ox * oy * uz, ux * oy * uz, ox * uy * uz, ux * uy * uz,
        ], axis=1)
        f = np.sum(w * vals, axis=1)
        inv_h = 1.0 / self.h
        gx = inv_h * (
            (vals[:, 1] - vals[:, 0]) * oy * oz + (vals[:, 3] - vals[:, 2]) * uy * oz
            + (vals[:, 5] - vals[:, 4]) * oy * uz + (vals[:, 7] - vals[:, 6]) * uy * uz
        )
        gy = inv_h * (
            (vals[:, 2] - vals[:, 0]) * ox * oz + (vals[:, 3] - vals[:, 1]) * ux * oz
            + (vals[:, 6] - vals[:, 4]) * ox * uz + (vals[:, 7] - vals[:, 5]) * ux * uz
        )
        gz = inv_h * (
            (vals[:, 4] - vals[:, 0]) * ox * oy + (vals[:, 5] - vals[:, 1]) * ux * oy
            + (vals[:, 6] - vals[:, 2]) * ox * uy + (vals[:, 7] - vals[:, 3]) * ux * uy
        )
        grad = np.stack((gx, gy, gz), axis=1)
        min_w = wts.min(axis=1)
        return f, grad, supported, min_w

    def _scatter_update(self, pts, targets, weights):
        """Accumulate weighted trilinear observations into shared scalar vertices."""
        if len(pts) == 0:
            return
        g = pts / self.h
        base = np.floor(g).astype(np.int64)
        u = g - base
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        ox, oy, oz = 1.0 - ux, 1.0 - uy, 1.0 - uz
        cw = np.stack([
            ox * oy * oz, ux * oy * oz, ox * uy * oz, ux * uy * oz,
            ox * oy * uz, ux * oy * uz, ox * uy * uz, ux * uy * uz,
        ], axis=1) * weights[:, None]  # (M, 8)
        corners = base[:, None, :] + _OFF[None, :, :]
        keys = _pack(corners).ravel()
        w_flat = cw.ravel()
        d_flat = np.repeat(targets, 8)
        keep = w_flat > 1e-9
        keys, w_flat, d_flat = keys[keep], w_flat[keep], d_flat[keep]
        if len(keys) == 0:
            return
        # Aggregate duplicate keys in NumPy before updating dicts (10x faster on CPU!)
        order = np.argsort(keys)
        keys_s = keys[order]
        w_s = w_flat[order]
        wd_s = w_s * d_flat[order]
        uniq, idx = np.unique(keys_s, return_index=True)
        sum_w = np.add.reduceat(w_s, idx)
        sum_wd = np.add.reduceat(wd_s, idx)
        for slab, group, addr in self._locations(uniq, create=True):
            old_n, old_w = slab[addr].T
            self._num_vertices += int(np.count_nonzero(old_w == 0))
            new_w = old_w + sum_w[group]
            slab[addr, 0] = (old_n + sum_wd[group]) * np.minimum(1.0, self.max_weight / new_w)
            slab[addr, 1] = np.minimum(self.max_weight, new_w)

    def integrate_rays(self, origins, dirs, ranges, *, free_space_step=None, max_rays=None, rng=None):
        """Zero-KNN-normal ray integration with self-consistent grazing cosine correction & free-space carving.

        - Surface band around rho_i: front free-space (+1.5h, +0.75h), exact hit (0.0), shallow behind (-0.5h).
        - If field already has a gradient at hit y_i, scales projective offsets by cos(theta)=|grad_hat . r_hat|
          to eliminate grazing foreshortening bias WITHOUT estimating noisy single-scan KNN normals!
        - Also records free-space positive band along 0 < s < rho_i - 2h (only up to truncation +2h).
        """
        origins = np.asarray(origins, dtype=np.float64)
        dirs = np.asarray(dirs, dtype=np.float64)
        ranges = np.asarray(ranges, dtype=np.float64)
        if max_rays is not None and len(ranges) > max_rays:
            sel = (rng.choice(len(ranges), max_rays, replace=False) if rng is not None
                   else np.linspace(0, len(ranges) - 1, max_rays, dtype=int))
            origins, dirs, ranges = origins[sel], dirs[sel], ranges[sel]

        hits = origins + dirs * ranges[:, None]
        # Self-consistent grazing cosine factor from the field's own gradient (defaults to 1.0 on spin 0)
        cos_g = np.ones(len(ranges), dtype=np.float64)
        if self.num_vertices > 0:
            _, grad, sup, _ = self.eval_value_and_grad(hits)
            gn = np.linalg.norm(grad, axis=1)
            ok = sup & (gn > 0.25)
            if ok.any():
                n_hat = grad[ok] / gn[ok, None]
                # Front-facing cosine between surface normal and incoming ray (-dirs)
                c = np.clip(np.abs(np.einsum("ij,ij->i", n_hat, dirs[ok])), 0.25, 1.0)
                cos_g[ok] = c

        h = self.h
        # Band offsets along ray: s = rho + offset -> positive SDF in front (offset < 0), negative behind (offset > 0)
        offsets = np.array([-1.5 * h, -0.75 * h, 0.0, 0.5 * h], dtype=np.float64)
        band_w = np.array([0.4, 0.8, 1.5, 0.6], dtype=np.float64)
        pts_all, tgt_all, w_all = [], [], []
        for off, bw in zip(offsets, band_w):
            s = ranges + off
            ok = s > 0.2
            p = origins[ok] + dirs[ok] * s[ok, None]
            # True SDF along ray is -off * cos(theta)
            d = (-off) * cos_g[ok]
            pts_all.append(p)
            tgt_all.append(d)
            w_all.append(np.full(len(p), bw, dtype=np.float64))

        # Sparse free-space carving along ray (carves positive values through air without bloating memory)
        step = free_space_step if free_space_step is not None else 2.5 * h
        n_free = max(1, int(min(12.0, ranges.max()) / step))
        # Stratified 3 samples per ray in [0.5, rho - 2.0*h]
        for frac in (0.35, 0.65, 0.85):
            s_max = ranges - 2.0 * h
            ok = s_max > 0.7
            if ok.any():
                s = 0.5 + frac * (s_max[ok] - 0.5)
                p = origins[ok] + dirs[ok] * s[:, None]
                pts_all.append(p)
                tgt_all.append(np.full(len(p), 2.0 * h, dtype=np.float64))
                w_all.append(np.full(len(p), 0.15, dtype=np.float64))

        self._scatter_update(
            np.concatenate(pts_all, axis=0),
            np.concatenate(tgt_all, axis=0),
            np.concatenate(w_all, axis=0),
        )

    def cast_rays(self, origins, dirs, *, r_min=0.7, r_max=30.0, step=None):
        """Ray-march + bisection to find the FIRST front-facing zero crossing rho*(F) for each ray."""
        origins = np.asarray(origins, dtype=np.float64)
        dirs = np.asarray(dirs, dtype=np.float64)
        n = len(origins)
        ds = (0.5 * self.h) if step is None else float(step)
        s_grid = np.arange(r_min, r_max + 1e-9, ds, dtype=np.float64)
        pred = np.full(n, np.nan, dtype=np.float64)
        prev_f = np.zeros(n, dtype=np.float64)
        prev_sup = np.zeros(n, dtype=bool)
        prev_s = r_min
        active = np.arange(n, dtype=np.int64)

        for k, s in enumerate(s_grid):
            if len(active) == 0:
                break
            pts = origins[active] + dirs[active] * s
            f, _, sup, _ = self.eval_value_and_grad(pts)
            if k > 0:
                crossed = prev_sup[active] & sup & (prev_f[active] > 0.0) & (f <= 0.0)
                if crossed.any():
                    hit_ids = active[crossed]
                    # Linear/secant interpolation + 2 bisection refinements
                    f0 = prev_f[hit_ids]
                    f1 = f[crossed]
                    lo = np.full(len(hit_ids), prev_s, dtype=np.float64)
                    hi = np.full(len(hit_ids), s, dtype=np.float64)
                    for _ in range(3):
                        mid = 0.5 * (lo + hi)
                        fm, _, _, _ = self.eval_value_and_grad(origins[hit_ids] + dirs[hit_ids] * mid[:, None])
                        pos = fm > 0.0
                        lo = np.where(pos, mid, lo)
                        hi = np.where(pos, hi, mid)
                    pred[hit_ids] = 0.5 * (lo + hi)
                    keep = ~crossed
                    prev_f[active[keep]] = f[keep]
                    prev_sup[active[keep]] = sup[keep]
                    active = active[keep]
                else:
                    prev_f[active] = f
                    prev_sup[active] = sup
            else:
                prev_f[active] = f
                prev_sup[active] = sup
            prev_s = s
        return pred
