"""A screened Poisson displacement field estimated from nearby sheets, with sparse anchors."""

import numpy as np
from scipy import ndimage as nd
from scipy.fft import dctn, idctn
from store4 import axes
from measure import choice


def anchors(shape):
    return np.rint((np.array(list(np.ndindex(3, 3))) + 1) * np.array(shape) / 4).astype(
        int
    )


def correction(xs, site, clicks):
    # clicks is a sequence of (z index, transverse index, known depth).
    # Cannot consult a dense reference. Missing clicks are never replaced by true depths.
    origin, _, order = axes(site)
    bias = -2 if origin[order[-1]] < 3300 else 2
    shape = xs.shape[1:]
    n, m = shape
    Y, X = np.indices(shape, dtype="f")
    old = np.full(shape, np.nan, "f")
    nearest = np.full(shape, np.inf)
    votes = np.zeros(shape)
    if len(clicks) == 0:
        return old, old, old, old
    pts = np.array([p[:2] for p in clicks], int)
    h = np.array([p[2] for p in clicks], "f")
    ix = tuple(pts.T)
    ids = np.array([choice(xs, tuple(p), val) for p, val in zip(pts, h)])
    residuals = [val - xs[j, r, c] for j, (r, c), val in zip(ids, pts, h) if j >= 0]
    bias = np.clip(np.median(residuals), -2.5, 2.5) if residuals else 0.0
    # Reproduce the v4 vote, with the same guides and tie rule.
    for j in set(ids.tolist()) - {-1}:
        where = pts[ids == j]
        dist = np.minimum.reduce(
            [
                np.sqrt(
                    ((Y.astype(float) - r) / (n / 4)) ** 2
                    + ((X.astype(float) - c) / (m / 4)) ** 2
                )
                for r, c in where
            ]
        )
        take = np.isfinite(xs[j]) & (
            (dist < nearest) | ((dist == nearest) & (len(where) > votes))
        )
        old[take] = xs[j][take]
        votes[take] = len(where)
        nearest[take] = dist[take]
    # Sparse per-edge representation, in depth voxels.
    cut = xs + np.float32(bias)
    ok = np.isfinite(cut)
    edges = []
    for axis in [1, 2]:
        dif = np.diff(cut, axis=axis)
        k, i, j = np.nonzero(abs(dif) <= 8)
        edges.append(((i * m + j).astype("i"), cut[k, i, j], dif[k, i, j]))
    del dif
    den = 4 * (np.sin(np.pi * Y / (2 * n)) ** 2 + np.sin(np.pi * X / (2 * m)) ** 2)
    den[0, 0] = 1

    def integrate(div):
        spec = dctn(div, norm="ortho") / den
        spec[0, 0] = 0
        return idctn(spec, norm="ortho")

    # Interpolate anchor residuals with a smooth screened correction. Includes constant intercept.
    B = np.stack(
        [
            np.exp(-((Y - r) ** 2 + (X - c) ** 2) / (2 * (min(n, m) / 3.3) ** 2))
            for r, c in pts
        ]
    )
    A = np.zeros((len(h) + 1, len(h) + 1), "f")
    A[:-1, :-1] = B[:, ix[0], ix[1]] + 0.028 * np.eye(len(h))
    A[-1, :-1] = 1
    A[:-1, -1] = 1

    def fit(t):
        w = np.linalg.solve(A, np.r_[h - t[ix], np.float32(0.0)])
        return t + w[-1] + np.einsum("i,ijk->jk", w[:-1], B)

    t = fit(np.zeros(shape, "f"))
    for radius in [105, 38, 21]:
        div = np.zeros(shape, "f")
        for step, (loc, d, delta) in zip([m, 1], edges):
            weight = 1 / (1 + ((d - t.ravel()[loc]) / radius) ** 2) ** 2
            v = np.bincount(loc, delta * weight, minlength=n * m) / np.maximum(
                0.01, np.bincount(loc, weight, minlength=n * m)
            )
            div.ravel()[:-step] -= v[:-step]
            div.ravel()[step:] += v[:-step]
        raw = integrate(div)
        t = fit(raw)
    # Require agreement between the transported field and the traced sheet within the guide hull.
    # A large discrepancy is grounds for caution, not for extending a distant alternative.
    residual = t - (old + np.float32(bias))
    support = nd.gaussian_filter((abs(residual) <= 6).astype("f"), min(n, m) / 12)
    near = np.minimum.reduce([np.hypot((Y - r) / n, (X - c) / m) for r, c in pts])
    err = h - raw[ix]
    spread = np.median(abs(err - np.median(err)))
    # Compete near the transported position. Prefer previously traced regions and nearby guides.
    # Produce only depths actually predicted by the forest and never the field itself.
    best = np.full(shape, np.inf, "f")
    result = np.full(shape, np.nan, "f")
    for j, d in enumerate(cut):
        a, b = np.nonzero(ok[j])
        residual = abs(d[a, b] - t[a, b])
        linked = np.sum(ids == j)
        score = (
            residual
            - 2.5 * (linked > 0)
            - 0.7 * min(linked, 3)
            - 2 * (xs[j, a, b] == old[a, b])
        )
        use = (score < best[a, b]) & ((residual <= 13) | np.isfinite(old[a, b]))
        best[a[use], b[use]] = score[use]
        result[a[use], b[use]] = xs[j, a[use], b[use]]
    allow = (support > 0.18) & (near < 0.29) & (spread <= 6.0)
    result = np.where(allow, result, old)
    return old, old + np.float32(bias), result + np.float32(bias), t
