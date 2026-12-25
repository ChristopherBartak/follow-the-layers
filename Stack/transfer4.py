"""Joint ink and surface localization. Existing scores mapped through two known transverse coordinates."""

from store4 import *
from measure import choice
import tifffile as tif
from scipy.ndimage import map_coordinates
import csv


def locations(folder):
    data = {}
    for w, n in [(39, 4), (40, 2), (41, 5), (43, 7), (44, 8), (45, 3)]:
        name = manifest["xyz"][str(w)]
        with np.load(folder / f"maps{n}.npz") as f:
            t, y, a = [f[k] for k in ("t", "y", "a")]
        k = t > 0
        rc = np.array(np.where(k), dtype=float)
        xyz = (
            np.stack(
                [
                    map_coordinates(
                        tif.imread(path(name + j + ".tif")),
                        (32 * rc + 15.5) / 20,
                        order=1,
                        cval=-1.0,
                    )
                    for j in "xyz"
                ],
                1,
            )
            / 4
        )
        with np.load(folder / f"pred{n}.npz") as f:
            b, c = f["base"], f["blend"]
        data[w] = np.column_stack([xyz, t[k], y[k], a[k], b, c])
    return data


def ap(data, index, success):
    t, y = data[:, 3:5].T
    scores = np.rint(data[:, index] * 65535).astype(int)
    # All original annotated positives remain in the denominator, even for unavailable surfaces.
    tp = np.bincount(scores, weights=y * success, minlength=65536)[::-1]
    total = np.bincount(scores, weights=t, minlength=65536)[::-1]
    return float(np.sum(tp * tp.cumsum() / np.maximum(1, total.cumsum())) / y.sum())


def evaluate(data):
    allrows = []
    for s in "ABCDEFG":
        origin, size, order = axes(s)
        truth = np.load(f"truth{s}.npz")["ref"]
        center = tuple(np.array(truth.shape[1:]) // 2)
        for mode in [0, 3, 2]:
            xs = np.load(f"stack{s}{mode}.npz")["x"]
            for w, u in data.items():
                v = (u[:, :3] - origin)[:, order]
                take = ((v >= 0) & (v < size - [3, 3, 0])).all(1)
                if not take.any():
                    continue
                item = u[take]
                p = v[take]
                k = choice(xs, center, truth[(w - 39, *center)])
                z = (
                    np.full(len(item), np.nan)
                    if k < 0
                    else map_coordinates(xs[k], p[:, :2].T / 4, order=0, cval=np.nan)
                )
                allrows.append((s, mode, w, item, abs(z - p[:, 2])))
            del xs
    out = []
    for subset in [*"ABCDEFG", "BCDE", "FG", "BCDEFG", "ABCDEFG"]:
        for mode in (0, 3, 2):
            pairs = [
                (row, err) for s, m, w, row, err in allrows if s in subset and mode == m
            ]
            if not pairs:
                continue
            x = np.vstack([r for r, e in pairs])
            e = np.concatenate([e for r, e in pairs])
            if not x[:, 4].sum():
                continue
            r = dict(
                region=subset,
                method={0: "nearest", 3: "ordered", 2: "forest"}[mode],
                labeled=int(x[:, 3].sum()),
                ink=int(x[:, 4].sum()),
                within5=int(x[e <= 5, 4].sum()),
                wrong8=int(x[e > 8, 4].sum()),
                missing=int(x[~np.isfinite(e), 4].sum()),
            )
            for j, name in [(5, "primary"), (6, "concord3"), (7, "concord4")]:
                r[name] = ap(x, j, np.ones(len(x)))
                r[name + "_located"] = ap(x, j, e <= 5)
            out.append(r)
            print(
                subset,
                mode,
                r["ink"],
                r["within5"],
                *[
                    round(r[a], 4)
                    for a in (
                        "primary",
                        "concord4",
                        "primary_located",
                        "concord4_located",
                    )
                ],
                flush=True,
            )
    with open("transfer4.csv", "w", newline="") as f:
        z = csv.DictWriter(f, fieldnames=list(out[0]))
        z.writeheader()
        z.writerows(out)


if __name__ == "__main__":
    evaluate(locations(Path(os.environ.get("STROKE_WORK", "../Concord/stroke_work"))))
