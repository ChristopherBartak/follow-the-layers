"""Rasterize reference meshes into the evaluation frame. Never imported by the growth solver."""

from store4 import *
import tifffile as tif
from scipy.spatial import cKDTree
from scipy.ndimage import map_coordinates


def readsite(site, w, stride=4):
    org, shape, order = axes(site)
    p = manifest["xyz"][str(w)]
    a = np.stack([tif.imread(path(p + k + ".tif")) for k in "xyz"], -1)
    a = a[..., order] / 4 - org[order]
    r, c = np.where(((a >= -25) & (a < shape + 25)).all(2))
    shape_out = shape[:2] // stride
    if len(r) < 50:
        return np.full(shape_out, np.nan)
    rc = np.stack([r, c], axis=-1)
    tree = cKDTree(a[r, c, :2])
    pos = np.stack(np.mgrid[0 : shape[0] : stride, 0 : shape[1] : stride], -1).reshape(
        -1, 2
    )
    dist, I = tree.query(pos)
    use = dist < 7
    uv = rc[I[use]].astype(float)
    goal = pos[use]

    def ev(p):
        return np.stack(
            [
                map_coordinates(m, p.T, order=1, cval=np.nan)
                for m in a.transpose(2, 0, 1)
            ],
            1,
        )

    for _ in range(3):
        val = ev(uv)
        dy = ev(uv + [0.15, 0]) - ev(uv - [0.15, 0])
        dx = ev(uv + [0, 0.15]) - ev(uv - [0, 0.15])
        det = dy[:, 0] * dx[:, 1] - dy[:, 1] * dx[:, 0]
        det = np.where(abs(det) > 0.1, det, np.nan)
        f, g = (goal - val[:, :2]).T
        uv += np.clip(
            0.30
            * np.stack([f * dx[:, 1] - g * dx[:, 0], g * dy[:, 0] - f * dy[:, 1]], 1)
            / det[:, None],
            -1,
            1,
        )
    val = ev(uv)
    d = val[:, 2]
    ok = (
        (np.linalg.norm(val[:, :2] - goal, axis=-1) < 0.05)
        & (d >= 2)
        & (d < shape[2] - 2)
    )
    out = np.full(len(pos), np.nan)
    out[use] = np.where(ok, d, np.nan)
    return out.reshape(shape_out)


if __name__ == "__main__":
    import sys

    for site in sys.argv[1:]:
        obs = []
        for w in range(39, 46):
            r = readsite(site, w)
            obs.append(r)
            print(
                site,
                w,
                "%.3f" % np.isfinite(r).mean(),
                np.round(r[tuple(np.array(r.shape) // 2)], 2),
                flush=True,
            )
        np.savez_compressed("truth" + site + ".npz", ref=np.array(obs))
