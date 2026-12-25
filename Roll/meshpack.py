"""Pack all valid positions, quad connectivity and local flattenings, and export textured OBJ."""

from stitch import *
from flatten import flatten


def geometry(root, key):
    p = root / "sheets" / (key + ".npz")
    lo, d, m = loadmesh(p)
    r, c = np.indices(d.shape)
    shifts = np.load(p)["delta"].astype("i4").cumsum(2) / 128
    y, x = r + shifts[0], c + shifts[1]
    b = 1536 if root.name == "Roll" else 3648
    xyz = (
        np.stack([2112 + 6 * (c + lo[1]), b + d * 0.5 - 2, 2112 + 6 * (r + lo[0])], 2)
        * 4
    )
    y *= 6
    x *= 6
    return xyz, d >= 0, m, y, x


def pack(root, base):
    rows = list(csv.DictReader((root / "sheets.csv").open()))
    worst = 0.0
    smallest = 1e6
    for k, row in enumerate(rows):
        key = row["id"]
        p = root / "sheets" / (key + ".npz")
        lo, d, m = loadmesh(p)
        uv = base / (key + ".npz")
        if uv.exists():
            q = np.load(uv)
            Y, X = q["Y"], q["X"]
        else:
            dep = np.where(d < 0, np.nan, d.astype("f") * 0.5 - 2)
            Y, X, stats = flatten(dep * (4 / 6))
        offsets = np.rint(128 * (np.stack([Y, X]) - np.indices(d.shape))).astype(int)
        dif = np.diff(offsets, axis=2, prepend=0)
        assert abs(dif).max() < 32768
        np.savez_compressed(p, lo=lo, d=d, bits=np.packbits(m), delta=dif.astype("i2"))
        xyz, v, mask, y, x = geometry(root, key)
        assert np.array_equal(mask, m)
        worst = max(worst, float(abs(Y * 6 - y).max()), float(abs(X * 6 - x).max()))
        # Check both triangles of every quad, with the same diagonal as the OBJ export.
        i, j = np.where(m)
        D = np.stack([y, x], -1)
        t = D[i, j]
        b = D[i + 1, j]
        a = D[i, j + 1]
        c = D[i + 1, j + 1]
        for u, v in [(b - t, c - t), (c - t, a - t)]:
            det = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            smallest = min(smallest, float(det.min()))
        if k % 250 == 0:
            print(k, flush=True)
    assert smallest > 0 and worst < 0.024
    summary = dict(
        pieces=len(rows), max_axis_error_voxels=worst, min_triangle_double_area=smallest
    )
    (root / "meshpack.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def obj(root, key, target):
    from PIL import Image
    import shutil

    xyz, v, m, y, x = geometry(root, key)
    target.mkdir(exist_ok=False, parents=True)
    tex = root / "ct" / (key + ".jpg")
    if tex.exists():
        row = next(
            r for r in csv.DictReader((root / "ct.csv").open()) if r["id"] == key
        )
        H, W = Image.open(tex).size[::-1]
        y -= int(row["offset_y"])
        x -= int(row["offset_x"])
        shutil.copy2(tex, target / "surface.jpg")
        shutil.copy2(tex.with_suffix(".png"), target / "mask.png")
        (target / "surface.mtl").write_text(
            "newmtl CT\nKd 1 1 1\nmap_Kd -clamp on surface.jpg\nmap_d -clamp on mask.png\n"
        )
    else:
        H, W = y.max() + 1, x.max() + 1
    index = np.zeros(v.shape, int)
    index[v] = np.arange(v.sum()) + 1
    with (target / "surface.obj").open("w") as f:
        f.write(
            "# PHerc.139 native voxel positions. UV outside a masked scan is unobserved.\n"
        )
        if tex.exists():
            f.write("mtllib surface.mtl\nusemtl CT\n")
        np.savetxt(f, xyz[v], fmt="v %.2f %.2f %.2f")
        np.savetxt(f, np.stack([x[v] / W, 1 - y[v] / H], 1), fmt="vt %.8f %.8f")
        i, j = np.where(m)
        q = np.stack(
            [index[i, j], index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]], 1
        )
        assert q.min() > 0
        for a, b, c, d in q:
            f.write(f"f {a}/{a} {b}/{b} {c}/{c} {d}/{d}\n")
    print(key, len(q), "faces")


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "pack":
        pack(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        obj(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
