"""Direct step12 mesh adapter. Uses the matched rasterizer in Competitor/paired.py."""

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
import hashlib


def raster(p, world, order):
    """Only accepts final ScrollFiesta ZYX triangle OBJs, working coordinates."""
    pad, n = 0, 128
    lines = p.read_text().splitlines()
    vals = np.array(
        [list(map(float, line.split()[1:4])) for line in lines if line.startswith("v ")]
    )
    f = (
        np.array(
            [
                list(map(int, line.split()[1:4]))
                for line in lines
                if line.startswith("f ")
            ]
        )
        - 1
    )
    if not len(f) or f.min() < 0 or f.max() >= len(vals):
        raise ValueError("Invalid triangle index")
    q = (vals[:, ::-1] - world)[:, order] - pad
    if not ((q >= -0.1).all() and (q <= 128.1).all()):
        raise ValueError("Expected world ZYX at the supplied XYZ origin and resolution")
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    count, labels = connected_components(
        coo_matrix((np.ones(len(edges)), edges.T), shape=(len(q), len(q))),
        directed=False,
    )
    out = np.full((count, n // 4, n // 4), np.nan, "f")
    bad = np.zeros_like(out, bool)
    # No truth inside this rasterizer. Do not prefer the closer depth at an overhang.
    for a, b, c in f:
        r, u, d = q[a]
        dr1, du1, d1 = q[b] - q[a]
        dr2, du2, d2 = q[c] - q[a]
        det = dr1 * du2 - dr2 * du1
        if abs(det) < 1e-10:
            continue
        lo = np.maximum(0, np.ceil((q[[a, b, c], :2].min(0) - 2) / 4).astype(int))
        hi = np.minimum(
            n // 4 - 1, np.floor((q[[a, b, c], :2].max(0) - 2) / 4).astype(int)
        )
        if (hi < lo).any():
            continue
        i, j = np.mgrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1]
        v = i * 4 + 2 - r
        w = j * 4 + 2 - u
        t1 = (v * du2 - w * dr2) / det
        t2 = (w * dr1 - v * du1) / det
        y = d + d1 * t1 + d2 * t2
        ok = (t1 >= -1e-6) & (t2 >= -1e-6) & (t1 + t2 <= 1 + 1e-6) & (y >= 0) & (y < n)
        inside = (labels[a], i[ok], j[ok])
        bad[inside] |= abs(out[inside] - y[ok]) > 0.01
        out[inside] = y[ok]
    out[bad] = np.nan
    obj = dict(
        vertices=len(vals),
        triangles=len(f),
        ambiguity=int(bad.sum()),
        comp=count,
        obj_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
    )
    return out, obj
