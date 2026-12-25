"""Join tiles by exact ridge identity. A face is owned by just one tile."""

from inputs import *
from scipy import ndimage as nd
import csv, itertools
from functools import lru_cache

work = Path("run")
out = Path("Private/Roll")
area = (6 * 0.0009596) ** 2


@lru_cache(16)
def read(s):
    return np.load(work / (s + ".npz"))["x"]


def start(s):
    return np.array([int(s[1]), int(s[2])]) * 128


def overlap(a, b):
    sa = start(a)
    sb = start(b)
    lo = np.maximum(sa, sb)
    hi = np.minimum(sa, sb) + 160
    if (hi <= lo).any():
        return None

    def part(k, p):
        return read(k)[(slice(None),) + tuple(map(slice, lo - p, hi - p))]

    return part(a, sa), part(b, sb)


def pairs(a, b):
    x, y = overlap(a, b)

    def index(v):
        k, i, j = np.where(v >= 0)
        return (i * v.shape[2] + j) * 3000 + v[k, i, j], k

    p, k = index(x)
    q, l = index(y)
    _, ia, ib = np.intersect1d(p, q, assume_unique=True, return_indices=True)
    count = np.bincount(k[ia] * len(y) + l[ib], minlength=len(x) * len(y)).reshape(
        len(x), len(y)
    )
    for i, j in zip(*np.where(count >= 45)):
        v, w = x[i], y[j]
        mask = (v >= 0) & (w >= 0)
        delta = abs(v[mask] - w[mask])
        n = count[i, j]
        f = n / mask.sum()
        share = min(n / count[i].sum(), n / count[:, j].sum())
        yield dict(
            a=a,
            i=int(i),
            b=b,
            j=int(j),
            n=int(n),
            fraction=float(f),
            share=float(share),
            bad=int((delta > 10).sum()),
        )


def join(ss):
    edges = []
    for a, b in itertools.combinations(ss, 2):
        if abs(start(a) - start(b)).sum() == 128:
            edges.extend(pairs(a, b))
    owner = {}
    groups = {}
    for s in ss:
        for i in range(len(read(s))):
            g = (s, i)
            owner[g] = g
            groups[g] = {s: i}
    for e in sorted(edges, key=lambda r: -r["n"] * r["share"] * r["fraction"]):
        u, v = owner[e["a"], e["i"]], owner[e["b"], e["j"]]
        if e["fraction"] < 0.97 or e["share"] < 0.85 or e["bad"] > 0:
            e["action"] = "weak"
            continue
        if u == v:
            e["action"] = "cycle"
            continue
        A, B = groups[u], groups[v]
        if A.keys() & B.keys():
            e["action"] = "tile"
            continue
        conflict = False
        for a, b in itertools.product(A, B):
            ov = overlap(a, b)
            if ov is None:
                continue
            f, g = ov[0][A[a]], ov[1][B[b]]
            common = (f >= 0) & (g >= 0)
            if (abs(f[common] - g[common]) > 10).any():
                conflict = True
                break
        if conflict:
            e["action"] = "depth"
            continue
        e["action"] = "join"
        for b, j in B.items():
            owner[b, j] = u
        A.update(B)
        del groups[v]
    return list(groups.values()), edges


def table(path, rows):
    with open(path, "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def faces(x):
    ok = x >= 0
    m = ok[:-1, :-1] & ok[:-1, 1:] & ok[1:, :-1] & ok[1:, 1:]
    i = abs(np.diff(x, axis=0)) <= 16
    j = abs(np.diff(x, axis=1)) <= 16
    return m & i[:, 1:] & i[:, :-1] & j[1:] & j[:-1]


def crop(s):
    i, j = map(int, s[1:])
    return (
        slice(16 if i else 0, 144 if i < 7 else 159),
        slice(16 if j else 0, 144 if j == 0 else 159),
    )


def assemble(g):
    lo = np.min([start(s) for s in g], axis=0)
    hi = np.max([start(s) for s in g], axis=0) + 160
    d = np.full(hi - lo, -1, "i2")
    mask = np.zeros(hi - lo - 1, bool)
    dispute = np.zeros_like(d, bool)
    for s, i in sorted(g.items()):
        z, x = start(s) - lo
        v = read(s)[i]
        t = d[z : z + 160, x : x + 160]
        dispute[z : z + 160, x : x + 160] |= (t >= 0) & (v >= 0) & (t != v)
        t[v >= 0] = v[v >= 0]
        m = mask[z : z + 159, x : x + 159]
        m[crop(s)] = faces(v)[crop(s)]
    mask &= faces(np.where(dispute, -1, d))
    return lo, d, mask


def split(g):
    lo, d, m = assemble(g)
    label, n = nd.label(m)
    sizes = np.bincount(label.ravel())
    for j, s in enumerate(nd.find_objects(label), 1):
        if sizes[j] < 100:
            continue
        ok = label[s] == j
        c = d[tuple(slice(v.start, v.stop + 1) for v in s)]
        r = np.zeros_like(c, bool)
        for i, k in np.ndindex(2, 2):
            r[i : i + ok.shape[0], k : k + ok.shape[1]] |= ok
        # Return explicit faces. Never infer extra quads from an arbitrary mask of vertices.
        yield lo + [v.start for v in s], np.where(r, c, -1), ok


def loadmesh(p):
    a = np.load(p)
    return (
        a["lo"],
        a["d"],
        np.unpackbits(a["bits"], count=np.prod(np.array(a["d"].shape) - 1))
        .astype(bool)
        .reshape(np.array(a["d"].shape) - 1),
    )


def main(ss):
    out.mkdir(exist_ok=True, parents=True)
    groups, edges = join(ss)
    table(out / "links.csv", edges)
    rows = []
    q = out / "sheets"
    q.mkdir(exist_ok=True)
    for idx, g in enumerate(groups):
        if idx % 100 == 0:
            print("group", idx, len(groups), flush=True)
        for k, (lo, d, m) in enumerate(split(g)):
            key = "p%04d_%02d" % (idx, k)
            n = int(m.sum())
            core = int(nd.binary_erosion(m, np.ones((3, 3))).sum())
            np.savez_compressed(q / (key + ".npz"), lo=lo, d=d, bits=np.packbits(m))
            rows.append(
                dict(
                    id=key,
                    quads=n,
                    cm2=n * area,
                    core_quads=core,
                    zspan_mm=((np.ptp(np.where(m.any(1))[0]) + 1) * 6 * 0.009596),
                    parts=" ".join(s + ":" + str(i) for s, i in sorted(g.items())),
                )
            )
    rows.sort(key=lambda x: -x["quads"])
    table(out / "sheets.csv", rows)
    print(
        "SHEETS",
        len(rows),
        sum(r["cm2"] for r in rows),
        sum(r["core_quads"] * area for r in rows),
        rows[:2],
        flush=True,
    )


if __name__ == "__main__":
    import sys

    main(sys.argv[1:] or [name(i, j) for i in range(8) for j in range(2)])
