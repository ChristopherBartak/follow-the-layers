"""Build a private offline view with synchronized horizontal sections and unfolded samples."""

from xray import *
from flatten import flatten
from measure import choice
from PIL import Image
import io, base64


def encode(a, sz=960):
    im = Image.fromarray(a)
    if im.width > sz:
        im = im.resize((sz, round(sz * im.height / im.width)), Image.Resampling.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def coords(a):
    return np.where(np.isfinite(a), np.rint(a * 10), -1).astype(int).tolist()


def build(folder, out):
    xs = np.load("stackA2.npz")["x"]
    base = np.load("stackA3.npz")["x"]
    ref = np.load("truthA.npz")["ref"]
    rows = np.arange(24, 217, 24)
    d = dict(heights=(rows * 4 + 5376).tolist(), ct=[], pages=[])
    for row in rows:
        a = slab("A", row * 4, row * 4 + 1)[0].T
        d["ct"].append(encode(a, 1152))
    for w in [45, 44, 43, 39]:
        truth = ref[w - 39]
        rc = (120, 144)
        idx = choice(xs, rc, truth[rc])
        j = choice(base, rc, truth[rc])
        prefix = "A" + str(idx)
        z = refine(xs[idx], "A")
        Y, X, _ = flatten(z)
        with np.load(folder / (prefix + ".npz")) as f:
            ct = f["ct"]
            valid = f["valid"]
            dep = f["depths"].tolist()
        d["depths"] = dep
        e = abs(truth - z)
        ob = dict(
            w=w,
            idx=idx,
            stats=json.loads((folder / (prefix + ".json")).read_text()),
            hit=round(100 * (e <= 5).sum() / np.isfinite(e).sum(), 1),
            y=coords(z[rows]),
            base=coords(refine(base[j], "A")[rows]),
            ref=coords(truth[rows]),
            mapx=coords(1152 * X[rows] / X.max()),
            mapy=coords(576 * Y[rows] / Y.max()),
            views=[],
        )
        for i in range(len(dep)):
            ob["views"].append(encode(gray(ct[..., i], valid), 882))
        d["pages"].append(ob)
    (out / "Atlas.html").write_text(
        (here / "atlas.html")
        .read_text()
        .replace("/*DATA*/null", json.dumps(d, separators=(",", ":")))
    )


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]), Path(sys.argv[2]))
