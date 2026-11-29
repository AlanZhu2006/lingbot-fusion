"""Measured return centroids in the same physical cells as the trilinear field."""
import numpy as np

from .scalar_field import _pack


class ReturnAnchors:
    def __init__(self, field):
        self.field = field
        self.moments = {}

    def add(self, pts):
        keys = _pack(np.floor(pts / self.field.h).astype(np.int64))
        unique, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
        sums = np.column_stack([np.bincount(inverse, weights=x) for x in pts.T] + [counts])
        for slab, group, addr in self.field._locations(unique, create=True):
            key = id(slab)
            if key not in self.moments:
                self.moments[key] = np.zeros((len(slab), 4))
            self.moments[key][addr] += sums[group]

    def centers(self, pts):
        keys = _pack(np.floor(pts / self.field.h).astype(np.int64))
        data = np.zeros((len(pts), 4))
        for slab, group, addr in self.field._locations(keys):
            if id(slab) in self.moments:
                data[group] = self.moments[id(slab)][addr]
        valid = data[:, 3] > 0
        return data[valid, :3] / data[valid, 3, None], valid
