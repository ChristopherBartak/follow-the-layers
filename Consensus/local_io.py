"""Local helpers from the Version 7 comparison tools."""
import base64
from itertools import product
import numpy as np
from inputs import manifest, locate, get, blosc
H, S = 13, 128

def click_indices(a, world):
    v = np.asarray(world, float)
    if (
        v.ndim != 2
        or v.shape[1:] != (3,)
        or not 1 <= len(v) <= 128
        or not np.isfinite(v).all()
    ):
        raise ValueError(
            "Supply 1 to 128 finite level-2 world XYZ triples as a JSON array."
        )
    coords = (v - a["world_xyz"])[:, a["order"]]
    if (coords < 0).any() or (coords >= 128).any():
        raise ValueError("Guide outside cube bounds.")
    rc = np.clip(np.rint((coords[:, :2] - 2) / 4).astype(int), 0, 31)
    if len(np.unique(rc, axis=0)) < len(rc):
        raise ValueError("Keep only one guide per grid position.")
    return [(r, c, float(d)) for (r, c), d in zip(rc, coords[:, 2])]


def encode(x):
    return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()


def cube(world):
    start = world - H
    end = world + S + H
    a = np.empty((S + 2 * H,) * 3, dtype="u1")
    for p in product(
        *[range(i // 192, (j - 1) // 192 + 1) for i, j in zip(start, end)]
    ):
        k = manifest["recto"] + "/".join(map(str, p[::-1]))
        if not locate(k).exists():
            get(k)
        b = np.frombuffer(blosc.decompress(locate(k).read_bytes()), "u1").reshape(
            (192,) * 3
        )
        pos = np.array(p) * 192
        l = np.maximum(pos, start)
        h = np.minimum(pos + 192, end)

        def sl(t):
            return tuple(slice(i, j) for i, j in zip((l - t)[::-1], (h - t)[::-1]))

        a[sl(start)] = b[sl(pos)]
    return a


