"""Lossless sparse storage. Shared returns reference an earlier raster of the same exposure."""

import numpy as np

# Each parent is decoded first. The scored loader requests only the withheld raster.
PARENTS = {"4": "16", "64": "16", "64_wh": "64", "32_wh": "64_wh"}


def encode(obs, extra):
    values = {**obs, **extra}
    packed = {}
    for key, parent in PARENTS.items():
        if "idx" + key not in extra:
            continue
        if "idx" + parent not in values:
            parent = "16"
        base, bz = values["idx" + parent], values["z" + parent]
        ix, z = extra["idx" + key], extra["z" + key]
        _, i, j = np.intersect1d(base, ix, assume_unique=True, return_indices=True)
        same = bz[i].view("u4") == z[j].view("u4")
        keep = np.zeros(len(base), bool)
        keep[i[same]] = True
        add = np.ones(len(ix), bool)
        add[j[same]] = False
        packed["keep" + key] = np.packbits(keep)
        # Byte plane separation preserves all float mantissa bits.
        for field, array in (
            ("idx", np.diff(ix[add], prepend=np.int32(0)).astype("<i4")),
            ("z", z[add].astype("<f4")),
        ):
            packed[field + key] = array.view("u1").reshape(-1, 4).T.copy()
    return packed


def decode(obs, packed):
    values = dict(obs)
    for key, parent in PARENTS.items():
        if "keep" + key not in packed:
            continue
        if "idx" + parent not in values:
            parent = "16"
        base, bz = values["idx" + parent], values["z" + parent]
        mask = np.unpackbits(packed["keep" + key], count=len(base)).astype(bool)
        unpack = lambda name, dtype: np.ascontiguousarray(packed[name + key].T).ravel().view(dtype)
        idx = np.r_[base[mask], unpack("idx", "<i4").cumsum(dtype="i4")]
        z = np.r_[bz[mask], unpack("z", "<f4")]
        order = idx.argsort()
        values["idx" + key], values["z" + key] = idx[order], z[order]
    return values
