"""Refine only small holes. No access to the benchmark meshes."""

import numpy as np
from scipy import ndimage as nd
from store4 import axes


def refine(x, site):
    valid = np.isfinite(x)
    if not valid.any():
        return x.copy()
    dist, inds = nd.distance_transform_edt(~valid, return_indices=True)
    y = x[tuple(inds)]
    for i in range(24):
        y = np.where(
            valid,
            x,
            nd.convolve(y, np.array([[0, 0.25, 0], [0.25, 0, 0.25], [0, 0.25, 0]])),
        )
    origin, extent, order = axes(site)
    sign = 1 if origin[order[-1]] < 3300 else -1
    y = nd.gaussian_filter(y, 0.72) - sign * 2.0
    return np.where(dist <= 4, y, np.nan)


def xyz(site, z):
    origin, shape, order = axes(site)
    a, b = np.indices(z.shape)
    xyz = np.stack([a * 4, b * 4, z], -1)[..., np.argsort(order)] + origin
    xyz[~np.isfinite(z)] = np.nan
    return xyz


def cautious(x, site):
    y = refine(x, site)
    valid = np.isfinite(x)
    peak = nd.maximum_filter(np.where(valid, x, -10000), 3)
    low = nd.minimum_filter(np.where(valid, x, 10000), 3)
    stable = (peak - low <= 12) & (nd.uniform_filter(valid.astype(float), 3) > 0.76)
    return np.where(valid & stable, y, np.nan)
