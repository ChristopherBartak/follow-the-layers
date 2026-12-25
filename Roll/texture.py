"""Stream CT in Z slabs. Each stored row corresponds to one owned quad, 6x6 samples, half-open."""

from stitch import *
import threading


def block(k):
    p = locate(k)
    if p.exists():
        b = p.read_bytes()
    else:
        for i in range(4):
            try:
                with ur.urlopen(host + k, timeout=45) as f:
                    b = f.read(128**3 + 1)
                assert len(b) == 128**3
                break
            except Exception as e:
                if getattr(e, "code", 0) == 404:
                    return None
                if i == 3:
                    raise
                time.sleep(1 + i)
    assert len(b) == 128**3
    return b


def raw(z):
    # Columns 17..29. Rows 15..20. Holes in the Zarr are explicitly invalid here.
    a = np.zeros((128, 13 * 128, 6 * 128), "u1")
    ok = np.zeros((13, 6), bool)
    dig = {}

    def one(ij):
        i, j = ij
        k = manifest["ct"] + "%d/%d/%d" % (z, 15 + j, 17 + i)
        b = block(k)
        dig[k] = hashlib.sha256(b).hexdigest() if b is not None else "absent"
        if b is not None:
            a[:, i * 128 : i * 128 + 128, j * 128 : j * 128 + 128] = (
                np.frombuffer(b, "u1").reshape((128,) * 3).transpose(0, 2, 1)
            )
            ok[i, j] = True

    with ThreadPoolExecutor(11) as ex:
        list(ex.map(one, np.ndindex(ok.shape)))
    return a, ok, dig


def render(z, base):
    p = base / ("%02d.npz" % z)
    if p.is_file():
        return
    # Require all four corners and the entire 6 x 6 interior within one slab.
    # Straddling faces are intentionally omitted from the evidence count.
    startz = (z * 128 - 2112 + 5) // 6
    endz = ((z + 1) * 128 - 2112) // 6
    # A slab touching two ownership strips uses both pairs of tiles.
    seq = [
        name(i, j)
        for i, j in np.ndindex(8, 2)
        if 128 * i + crop(name(i, j))[0].start < endz
        and 128 * i + crop(name(i, j))[0].stop > startz
    ]
    while not all((work / (s + ".npz")).exists() for s in seq):
        time.sleep(3)
    print("begin", z, seq, flush=True)
    a, ok, dig = raw(z)
    keys = []
    pixels = []
    for s in seq:
        for k, x in enumerate(read(s)):
            sub = crop(s)
            ys, xs = np.where(faces(x)[sub])
            if not len(ys):
                continue
            ys += sub[0].start
            xs += sub[1].start
            y = ys + start(s)[0]
            c = xs + start(s)[1]
            m = (y >= startz) & (y < endz) & (c * 6 >= 64) & (c * 6 + 6 <= 1728)
            yy, cc = ys[m], xs[m]
            yr, cr = y[m], c[m]
            if not len(yy):
                continue
            h = np.stack([x[yy + i, cc + j] for i, j in np.ndindex(2, 2)], 1)
            u = h * 0.5 - 384 - 2
            keep = (u.min(1) >= 0) & (u.max(1) < 767)
            u = u[keep]
            yr = yr[keep]
            cr = cr[keep]
            h = h[keep]
            if not len(yr):
                continue
            Y, X = np.indices((6, 6)).reshape(2, -1).astype("f")
            w = np.stack(
                [
                    (1 - Y / 6) * (1 - X / 6),
                    (1 - Y / 6) * X / 6,
                    Y / 6 * (1 - X / 6),
                    Y * X / 36,
                ]
            )
            d = u.astype("f") @ w
            iy = (yr * 6 + 2112 - z * 128)[:, None] + Y.astype(int)
            ix = (cr * 6 - 64)[:, None] + X.astype(int)
            id = d.astype(int)
            good = (ok[ix // 128, id // 128] & ok[ix // 128, (id + 1) // 128]).all(1)
            f = d - id
            val = (a[iy, ix, id] * (1 - f) + a[iy, ix, id + 1] * f).round().astype("u1")
            keys.append(((yr[good] * 288 + cr[good]) * 3000 + h[good, 0]).astype("i4"))
            pixels.append(val[good])
    outkeys = np.concatenate(keys)
    pix = np.concatenate(pixels)
    assert len(np.unique(outkeys)) == len(outkeys)
    np.savez_compressed(p, k=outkeys, p=pix, xy=a[64].T, ok=ok)
    p.with_suffix(".json").write_text(json.dumps(dig, sort_keys=True))
    print(z, len(dig), int(ok.sum()), len(outkeys), len(outkeys) * area, flush=True)


if __name__ == "__main__":
    import sys

    base = work / "bands"
    base.mkdir(exist_ok=True, parents=True)
    for z in list(map(int, sys.argv[1:])) or [
        42,
        43,
        44,
        45,
        46,
        47,
        41,
        40,
        39,
        38,
        37,
        36,
        35,
        48,
        49,
        50,
        51,
        52,
        53,
        54,
        55,
        56,
        57,
        58,
    ]:
        render(z, base)
