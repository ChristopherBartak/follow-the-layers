"""Least-squares 2D unfolding with local rotations, inverse sampling and measured strain."""

import numpy as np
from scipy import ndimage as nd
from scipy.fft import dctn, idctn
from patch import xyz


def support(d):
    good = np.isfinite(d)
    return good, d[
        tuple(
            nd.distance_transform_edt(
                ~good, return_indices=True, return_distances=False
            )
        )
    ]


def flatten(depth):
    valid, a = support(depth)
    p, q = np.indices(a.shape, dtype=float)
    h, w = a.shape
    # Compute the 2D square root of the graph metric. Grids use 4 CT voxels between vertices.
    v, u = np.gradient(nd.gaussian_filter(a, 1.0) / 4)
    v, q0 = np.clip(v, -1.7, 1.7), np.clip(u, -1.7, 1.7)
    u = q0
    div = 1 + np.sqrt(1 + v * v + u * u)
    A, B, C = 1 + v * v / div, v * u / div, 1 + u * u / div
    den = 4 * (
        np.sin(np.arange(h) * np.pi / (2 * h))[:, None] ** 2
        + np.sin(np.arange(w) * np.pi / (2 * w)) ** 2
    )
    den[0, 0] = 1.0

    def integrate(x, y):
        dx = (x[1:] + x[:-1]) / 2
        dy = (y[:, 1:] + y[:, :-1]) / 2
        z = np.zeros_like(den)
        z[:-1] -= dx
        z[1:] += dx
        z[:, :-1] -= dy
        z[:, 1:] += dy
        return idctn(dctn(z, norm="ortho") / den, norm="ortho")

    angle = np.zeros_like(p)
    for _ in range(18):
        s, c = np.sin(angle), np.cos(angle)
        Y = integrate(c * A - s * B, c * B - s * C)
        X = integrate(s * A + c * B, s * B + c * C)
        i, j = np.gradient(Y)
        l, m = np.gradient(X)
        angle = np.arctan2(l * A + (m - i) * B - j * C, i * A + (j + l) * B + m * C)

    def score(y, x):
        strain = []
        for axis in range(2):
            mask = np.diff(valid.astype("i"), axis=axis) == 0
            mask &= valid[:-1] if axis == 0 else valid[:, :-1]
            rest = np.sqrt(1 + np.diff(a / 4, axis=axis) ** 2)
            length = np.hypot(np.diff(y, axis=axis), np.diff(x, axis=axis))
            strain.append((length / rest - 1)[mask])
        return float(np.mean(np.abs(np.concatenate(strain))))

    det = i * m - j * l
    metrics = {
        "orthographic": score(p, q),
        "flattened": score(Y, X),
        "min_det": float(det.min()),
        "orientation_failures": int((det <= 0).sum()),
    }
    if det.min() <= 0:
        raise ValueError("fold in UV parameterization")
    return Y - Y.min(), X - X.min(), metrics


def inverse(Y, X, step=1):
    t, u = np.mgrid[0 : Y.max() : step / 4, 0 : X.max() : step / 4].astype("f")
    ij = np.stack([t * Y.shape[0] / Y.max(), u * X.shape[1] / X.max()])
    for _ in range(9):
        y, x = [
            nd.map_coordinates(v, ij, order=1, mode="nearest", output="f")
            for v in [Y, X]
        ]
        ij[0] += 0.78 * (t - y)
        ij[1] += 0.78 * (u - x)
    error = np.hypot(t - y, u - x)
    return ij, error < 0.08


def remap(depth, Y, X, step):
    ij, ok = inverse(Y, X, step)
    m = nd.map_coordinates(depth, ij, order=1, cval=np.nan)
    ok &= np.isfinite(m)
    y, x = ij * 4
    return np.where(ok[..., None], np.stack([y, x, m], -1), np.nan)


def export(site, depth, out):
    """Write a standard native tifxyz folder and explicit scale + validity mask."""
    from store4 import axes
    import tifffile, json

    origin, _, order = axes(site)
    Y, X, summary = flatten(depth)
    local = remap(depth, Y, X, 4)
    native = (local[..., np.argsort(order)] + origin) * 4.0
    low = np.nanmin(native, (0, 1))
    high = np.nanmax(native, (0, 1))
    out.mkdir(parents=True, exist_ok=True)
    for k, n in enumerate("xyz"):
        tifffile.imwrite(
            out / (n + ".tif"),
            np.nan_to_num(native[..., k], nan=-1.0).astype("f"),
            compression="deflate",
        )
    meta = dict(
        uuid=out.stem,
        format="tifxyz",
        type="seg",
        scale=[1 / 16, 1 / 16],
        bbox=[low.tolist(), high.tolist()],
    )
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return summary
