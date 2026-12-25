from store4 import *
import ctypes, subprocess


@lru_cache(None)
def compilelib():
    p = here / "forest.cpp"
    lib = Path("libforest4.so").resolve()
    subprocess.run(
        ["g++", "-O3", "-fPIC", "-std=c++17", "-shared", str(p), "-o", str(lib)],
        check=True,
    )
    f = ctypes.CDLL(str(lib)).solve
    f.argtypes = (
        [ctypes.c_void_p]
        + [ctypes.c_int] * 5
        + [ctypes.c_float]
        + [ctypes.c_void_p] * 3
    )
    return f


def extract(a, mode=2, limit=4.5, minimum=0.025):
    a = np.ascontiguousarray(a, "u1")
    r, c, d = a.shape
    if (
        min(a.shape) < 2
        or a.size >= 2**31
        or mode not in [0, 1, 2, 3]
        or not 0 < minimum <= 1
        or not 0 < limit <= 8.125
    ):
        raise ValueError("Unsupported block or solver parameter")
    mx = int(a.size // 10)
    cell = np.empty(mx, "i")
    z = np.empty(mx, "f")
    g = np.empty(mx, "i")
    n = compilelib()(
        a.ctypes.data,
        r,
        c,
        d,
        mx,
        mode,
        limit,
        cell.ctypes.data,
        z.ctypes.data,
        g.ctypes.data,
    )
    if n < 0:
        raise ValueError("too many peaks")
    count = np.bincount(g[:n])
    idx = np.flatnonzero(count >= minimum * r * c)
    idx = idx[np.argsort(-count[idx], kind="stable")]
    lookup = np.full(len(count), -1, "i")
    lookup[idx] = np.arange(len(idx))
    ids = lookup[g[:n]]
    good = ids >= 0
    out = np.full((len(idx), r * c), np.nan, "f")
    out[ids[good], cell[:n][good]] = z[:n][good]
    return out.reshape(len(idx), r, c)


if __name__ == "__main__":
    import sys

    for site in sys.argv[1:]:
        a = sample(site)
        for mode in [0, 3, 2]:
            if Path(f"stack{site}{mode}.npz").exists():
                continue
            t = time.time()
            x = extract(a, mode)
            print(
                site,
                mode,
                len(x),
                round(time.time() - t, 2),
                np.isfinite(x[:12]).mean((1, 2)).round(3),
                flush=True,
            )
            np.savez_compressed("stack" + site + str(mode) + ".npz", x=x)
