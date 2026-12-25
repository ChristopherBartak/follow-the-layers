from store4 import *
from patch import refine
from scipy import ndimage as nd


def ckeys(site):
    org, shape, order = axes(site)
    # Use all CT blocks in a transverse crop. Other axes are not segmented using reference meshes.
    return [
        manifest["ct"] + "/".join(map(str, k[::-1]))
        for k in itertools.product(
            *(
                range(i // 128, (i + s - 1) // 128 + 1)
                for i, s in zip(org, shape[order.argsort()])
            )
        )
    ]


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:]:
        k = ckeys(s)
        print(s, len(k), "to fetch", sum(not path(u).exists() for u in k), flush=True)
        if s == "A":
            fetch(k)
            print("ready", flush=True)


def slab(site, r0, r1):
    """One narrow Z range in XYZ volume. Return Z x transverse x depth."""
    org, shape, order = axes(site)
    a = np.zeros((r1 - r0, *shape[1:]), "u1")
    for k in ckeys(site):
        loc = (np.array(k.split("/")[-3:], int)[::-1] * 128 - org)[order] - [r0, 0, 0]
        low = np.maximum(0, loc)
        high = np.minimum(loc + 128, a.shape)
        if (high <= low).any():
            continue
        x = np.fromfile(path(k), "u1").reshape((128,) * 3).transpose(tuple(2 - order))
        a[tuple(map(slice, low, high))] = x[tuple(map(slice, low - loc, high - loc))]
    return a


def stack(site, coord, depths):
    """Render a parameterized sheet from CT in slices to keep memory low."""
    valid = np.isfinite(coord[..., 2])
    nearest = nd.distance_transform_edt(
        ~valid, return_distances=False, return_indices=True
    )
    filled = coord[tuple(nearest)]
    dy, dx = np.gradient(filled, axis=(0, 1))
    n = np.cross(dy, dx)
    n /= np.maximum(1.0e-6, np.linalg.norm(n, axis=2, keepdims=True))
    n[n[..., 2] < 0] *= -1
    s = np.zeros((*valid.shape, len(depths)), "u1")
    margin = int(np.max(np.abs(depths))) + 2
    h = axes(site)[1][0]
    for z in range(0, h, 96):
        low = max(0, z - margin)
        high = min(z + 96 + margin, h)
        use = valid & (coord[..., 0] >= z) & (coord[..., 0] < z + 96)
        src = slab(site, low, high)
        uv = coord[use] - np.array([low, 0, 0], "f")
        norm = n[use]
        for i, k in enumerate(depths):
            s[..., i][use] = nd.map_coordinates(src, (uv + norm * k).T, order=1, cval=0)
        del src
    return s


def gray(a, valid):
    use = a[valid]
    l, h = np.percentile(use, [0.8, 99.2])
    return np.where(
        valid, np.clip(7 + 242 * (a.astype("f") - l) / max(1, h - l), 0, 255), 0
    ).astype("u1")


def renderdemo(site, idx, out):
    from flatten import flatten, remap, export
    from PIL import Image

    x = np.load(f"stack{site}2.npz")["x"][idx]
    y = refine(x, site)
    Y, X, m = flatten(y)
    export(site, y, out / (site + str(idx) + ".tifxyz"))
    xyz = remap(y, Y, X, 1)
    depths = [-8, -6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, 8]
    ts = stack(site, xyz, depths)
    valid = np.isfinite(xyz[..., 0])
    np.savez_compressed(
        out / (site + str(idx) + ".npz"), ct=ts, depths=depths, valid=valid
    )
    for i, k in enumerate(depths):
        im = gray(ts[..., i], valid)
        Image.fromarray(im).save(out / (site + str(idx) + "d%d.jpg" % k), quality=95)
    m.update(
        valid_grid=int(np.isfinite(x).sum()),
        cells=int(x.size),
        flat_pixels=int(valid.sum()),
        rendered_area_mm2=float(valid.sum() * 0.009596**2),
    )
    (out / (site + str(idx) + ".json")).write_text(json.dumps(m, indent=2))
    return m
