"""Estimate local slope from weighted candidate edges and fit a sparse depth field."""

import numpy as np
from fusion import guided_estimate, samples, nd
from scipy.fft import dctn, idctn


def graph(s):
    x = s["ftl"]
    if s["sf"] is not x:
        x = np.concatenate([x, s["sf"]])
    n, m = x.shape[-2:]
    y, u = np.indices((n, m), dtype="f")
    edges = []
    for dim in [1, 2]:
        dif = np.diff(x, axis=dim)
        k, i, j = np.nonzero(abs(dif) <= 8.0)
        edges.append(
            ((i * m + j).astype("i"), x[k, i, j] + 0.5 * dif[k, i, j], dif[k, i, j])
        )
    den = 4 * (np.sin(np.pi * y / (2 * n)) ** 2 + np.sin(np.pi * u / (2 * m)) ** 2)
    den[0, 0] = 1
    return edges, den


def adjust(net, prior, g, radii=(10, 6, 4), reg=0.6, grad=0.3, lock=0.03, show=False):
    edges, den = net
    n, m = prior.shape
    t = prior.copy().astype("f")
    r, c, h = np.asarray(g).T
    ii = (r.astype(int), c.astype(int))
    yy, xx = np.indices((n, m), dtype="f")
    sigma = min(n, m) / 4.0
    B = np.stack(
        [
            np.exp(-((yy - i) ** 2 + (xx - j) ** 2) / (2 * sigma**2))
            for i, j in zip(r, c)
        ]
    )
    L = B[:, *ii] + np.eye(len(r), dtype="f") * reg
    M = np.linalg.inv(L)
    for radius in radii:
        div = np.zeros_like(t)
        for step, (loc, depth, delta) in zip([m, 1], edges):
            prev = t.ravel()
            a, b = prev[loc], prev[loc + step]
            w = (1 + ((depth - 0.5 * (a + b)) / radius) ** 2) ** -2
            diff = delta - (b - a)
            w /= 1 + (diff / 3.5) ** 2
            v = np.bincount(loc, diff * w, minlength=n * m) / (
                grad + np.bincount(loc, w, minlength=n * m)
            )
            div.ravel()[:-step] -= v[:-step]
            div.ravel()[step:] += v[:-step]
        spec = dctn(div, norm="ortho") / (den + lock)
        spec[0, 0] = 0
        t += idctn(spec, norm="ortho")
        err = h - t[ii]
        bias = np.median(err)
        t += bias + np.einsum("i,ijk->jk", M @ (err - bias), B)
    return t


def search(d, p, ct):
    return guided_estimate({**d, "prior": p}, ct)[1]
