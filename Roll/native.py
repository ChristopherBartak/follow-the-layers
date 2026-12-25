"""Materialize tifxyz and a compact UV mapping from an exact face mask."""

from stitch import *
from flatten import flatten, inverse
import tifffile


def uv(d, m):
    dep = np.where(d < 0, np.nan, d.astype("f") * 0.5 - 2)
    Y, X, stats = flatten(dep * (4 / 6))
    ij, ok = inverse(Y, X, 4)
    i, j = np.floor(ij).astype("i")
    ok &= (i >= 0) & (j >= 0) & (i < m.shape[0]) & (j < m.shape[1])
    ok[ok] &= m[i[ok], j[ok]]
    xyz = np.stack(
        [ij[1] * 6, nd.map_coordinates(dep, ij, order=1, cval=np.nan), ij[0] * 6], -1
    )
    valid = ok & np.isfinite(xyz[..., 1])
    xyz[~valid] = np.nan
    return xyz, stats, Y, X


def native(key, folder=out / "native", save_map=False):
    lo, d, m = loadmesh(out / "sheets" / (key + ".npz"))
    xyz, stats, Y, X = uv(d, m)
    xyz = (xyz + np.array([2112 + 6 * lo[1], 1536, 2112 + 6 * lo[0]])) * 4
    stats.update(
        id=key, quads=int(m.sum()), vertices=int(np.isfinite(xyz[..., 0]).sum())
    )
    p = folder / ("roll_" + key + ".tifxyz")
    p.mkdir(exist_ok=True, parents=True)
    for i, k in enumerate("xyz"):
        tifffile.imwrite(
            p / (k + ".tif"),
            np.nan_to_num(xyz[..., i], nan=-1).astype("f"),
            compression="deflate",
        )
    meta = dict(
        uuid=p.stem,
        format="tifxyz",
        type="seg",
        scale=[1 / 24, 1 / 24],
        bbox=[np.nanmin(xyz, (0, 1)).tolist(), np.nanmax(xyz, (0, 1)).tolist()],
    )
    (p / "meta.json").write_text(json.dumps(meta, indent=2))
    if save_map:
        np.savez_compressed(
            folder / (key + "_uv.npz"), Y=Y.astype("f"), X=X.astype("f")
        )
    return stats


if __name__ == "__main__":
    import sys

    keys = sys.argv[1:] or [
        r["id"] for r in list(csv.DictReader((out / "sheets.csv").open()))[:4]
    ]
    stats = []
    for k in keys:
        a = native(k, save_map=True)
        stats.append(a)
        print(a, flush=True)
    table(out / "native.csv", stats)
