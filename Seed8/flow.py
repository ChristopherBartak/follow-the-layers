"""CT-only differential transport. No learned candidates or reference inputs."""

import numpy as np
from scipy import ndimage as nd
from scipy.fft import dctn, idctn

INDEX = np.indices((32, 32), dtype="f")
DEN = np.sum(4 * np.sin(np.pi * INDEX / 64) ** 2, axis=0)
DEN[0, 0] = 1


def integrate(dr, dc):
    div = np.zeros((32, 32), "f")
    div[:-1] -= dr
    div[1:] += dr
    div[:, :-1] -= dc
    div[:, 1:] += dc
    return idctn(dctn(div, norm="ortho") / DEN, norm="ortho")


def tensor(ct, scale):
    ct = np.clip(ct, 32, 160).astype("f")
    g = np.gradient(nd.gaussian_filter(ct, scale))
    out = []
    for r, c in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]:
        x = nd.uniform_filter(g[r] * g[c], size=(4, 4, 2))
        out.append(x[2::4, 2::4, 1::2].copy())
    return np.stack(out)


def orient(tensor, sigma, depth):
    x = nd.gaussian_filter(tensor, (0, sigma / 4, sigma / 4, depth / 2))
    a, b, c, d, e, f = x
    # Principal axis of the symmetric structure tensor by five power iterations.
    u = np.zeros_like(a)
    v = u
    for _ in range(5):
        den = c + e * u + f * v
        u, v = (
            np.clip(h / np.maximum(1, den), -1.8, 1.8)
            for h in (a * u + d * v + e, d * u + b * v + f)
        )
    return np.stack((-4 * u, -4 * v))


def update(slope, z):
    g = np.stack(
        [
            nd.map_coordinates(u, [*INDEX, (z - 1) / 2], order=1, mode="nearest")
            for u in slope
        ]
    )
    dr, dc = g
    return integrate((dr[1:] + dr[:-1]) * 0.5, (dc[:, 1:] + dc[:, :-1]) * 0.5)


def fields(ct, clicks):
    t = tensor(ct, 1.7)
    zz = [np.full((32, 32), h, "f") for r, c, h in clicks]
    out = {}
    for name, s, d, steps in [("far", 9, 26, 4), ("broad", 6, 14, 4), ("mid", 4, 8, 5)]:
        slope = orient(t, s, d)
        for k, (r, c, h) in enumerate(clicks):
            z = zz[k]
            for step in range(steps):
                y = update(slope, z)
                z = 0.2 * z + 0.8 * (y - y[r, c] + h)
            zz[k] = z
        out[name] = np.stack(zz)
    return out


def predict(ct, clicks):
    # Every sheet is solved independently. The shared tensor only sees the raw CT.
    if ct.shape != (128,) * 3 or ct.dtype != np.uint8:
        raise ValueError("Expected a 128-cubed projected uint8 CT volume")
    if not clicks:
        return np.empty((0, 32, 32), "f")
    out = fields(ct, clicks)
    return 0.45 * out["broad"] + 0.55 * out["mid"]


def batch(src, dst):
    with np.load(src, allow_pickle=False) as f:
        if set(f.files) != {"ct", "clicks"}:
            raise ValueError("Unexpected archive fields")
        ct = f["ct"]
        h = f["clicks"]
    rows = [
        (w, d, 16, 16, np.clip(float(x) + d, 0, 127))
        for w, x in enumerate(h)
        if np.isfinite(x)
        for d in (0, -2, 2)
    ]
    z = predict(ct, [(r, c, j) for w, d, r, c, j in rows])
    np.savez_compressed(
        dst, rows=np.asarray(rows, dtype="f").reshape(-1, 5), transport=z
    )


if __name__ == "__main__":
    from pathlib import Path
    import sys

    dst = Path(sys.argv[1])
    dst.mkdir(parents=True, exist_ok=True)
    for src in map(Path, sys.argv[2:]):
        batch(src, dst / src.name)
        print(src.stem, flush=True)
