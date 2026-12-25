from stitch import *
import ctypes, subprocess
from PIL import Image


def mapper():
    path = work / "libraster.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(here5 / "raster.cpp"),
            "-o",
            str(path),
        ],
        check=True,
    )
    fn = ctypes.CDLL(str(path.resolve())).raster
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6
    fn.restype = ctypes.c_int
    return fn


def banddata():
    q = out / "xy"
    q.mkdir(exist_ok=True)
    inventory = {}
    keys = []
    samples = []
    for p in sorted((work / "bands").glob("*.npz")):
        b = np.load(p)
        inventory.update(json.loads(p.with_suffix(".json").read_text()))
        Image.fromarray(b["xy"]).save(q / (p.stem + ".png"))
        keys.append(b["k"])
        samples.append(b["p"])
    (out / "ct_inputs.json").write_text(json.dumps(inventory, indent=1, sort_keys=True))
    kk = np.concatenate(keys)
    order = np.argsort(kk)
    kk = kk[order]
    assert (np.diff(kk) > 0).all()
    return kk, np.vstack(samples)[order]


def paint():
    fn = mapper()
    kk, px = banddata()
    used = np.zeros(len(kk), bool)
    dst = out / "ct"
    dst.mkdir(exist_ok=True)
    rows = []
    for row in csv.DictReader((out / "flatten.csv").open()):
        key = row["id"]
        if int(row["orientation_failures"]):
            continue
        lo, d, m = loadmesh(out / "sheets" / (key + ".npz"))
        i, j = np.nonzero(m)
        k = ((lo[0] + i) * 288 + (lo[1] + j)) * 3000 + d[i, j]
        v = np.minimum(len(kk) - 1, np.searchsorted(kk, k))
        match = kk[v] == k
        if not match.any():
            continue
        v = v[match]
        i, j = i[match], j[match]
        assert not used[v].any()
        used[v] = True
        # Crop empty UV margins. Save each origin in the global flattened coordinate system.
        uv = np.load(work / "uv" / (key + ".npz"))
        Y, X = uv["Y"] * 6, uv["X"] * 6
        dy = max(0, int(Y[i, j].min()) - 24)
        dx = max(0, int(X[i, j].min()) - 24)
        shape = (int(Y[i, j].max()) + 25 - dy, int(X[i, j].max()) + 25 - dx)
        img = np.zeros(shape, "u1")
        valid = np.zeros_like(img)
        args = [(i * d.shape[1] + j).astype("i"), Y - dy, X - dx, px[v], img, valid]
        assert all(b.flags.c_contiguous for b in args)
        collisions = fn(len(i), d.shape[1], *shape, *[b.ctypes.data for b in args])
        Image.fromarray(img).save(dst / (key + ".jpg"), quality=95, optimize=False)
        Image.fromarray(valid * 255).convert("1").save(dst / (key + ".png"))
        rows.append(
            dict(
                id=key,
                observed=len(i),
                projected_cm2=area * len(i),
                pixels=int(valid.sum()),
                collisions=collisions,
                offset_y=dy,
                offset_x=dx,
            )
        )
        if len(rows) % 100 == 0:
            print(len(rows), flush=True)
    table(out / "ct.csv", rows)
    print(
        len(rows),
        used.sum(),
        len(kk),
        used.sum() * area,
        sum(r["pixels"] for r in rows),
        sum(r["collisions"] for r in rows),
    )


if __name__ == "__main__":
    paint()
