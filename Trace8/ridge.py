"""Transport surface tangents measured directly in CT using smoothed gradient products."""

from terrain import *


def normals(ct, sigma=(2.6, 2.6, 3.5)):
    raw = np.gradient(ct)

    def pool(y):
        # Step-two sampling keeps memory bounded.
        w = nd.uniform_filter(y, 2)[1::2, 1::2, 1::2]
        return nd.gaussian_filter(w, np.array(sigma) * 0.5)[::2, ::2, :]

    mat = np.array([[pool(raw[i] * raw[j]) for j in range(3)] for i in range(3)], "f")
    # Dominant orientation, initialized at the depth axis.
    v = mat[:, 2].copy()
    for k in range(4):
        v = np.einsum("ij...,j...->i...", mat, v)
        v /= np.maximum(np.linalg.norm(v, axis=0), 1e-6)
    strength = np.einsum("i...,ij...,j...->...", v, mat, v)
    anis = (strength / (np.einsum("ii...->...", mat) + 1.0) - 0.36) / 0.45
    slopes = -4 * v[:2] * v[2] / (0.02 + v[2] ** 2)
    return np.clip(slopes, -7, 7), np.clip(anis, 0, 1) * np.clip(
        (abs(v[2]) - 0.35) * 4, 0, 1
    )


def drift(net, data, p, g, steps=4, hold=0.02, alpha=0.6, reg=0.14):
    n, m = p.shape
    den = net[1]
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
    M = np.linalg.inv(B[:, *ii] + np.eye(len(r), dtype="f") * reg)
    t = p.copy()
    for j in range(steps):
        div = np.zeros_like(t)
        coords = np.stack([yy, xx, (t - 1.5) / 2])
        w = nd.map_coordinates(data[1], coords, order=1)
        for k in [0, 1]:
            u = nd.map_coordinates(data[0][k], coords, order=1)
            a, b = (slice(None, -1), slice(None)), (slice(1, None), slice(None))
            if k:
                a, b = a[::-1], b[::-1]
            v = 0.5 * ((u * w)[a] + (u * w)[b] - (t[b] - t[a]) * (w[a] + w[b]))
            div[a] -= v
            div[b] += v
        spec = dctn(div, norm="ortho") / (den + hold)
        spec[0, 0] = 0
        t += alpha * idctn(spec, norm="ortho")
        res = h - t[ii]
        bias = np.median(res)
        t += bias + np.einsum("i,ijk->jk", M @ (res - bias), B)
    return t
