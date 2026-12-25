"""Equal-footprint comparison of depth-axis CT profiles on the complete first crop."""

from xray import *
from measure import choice
import csv


def run():
    site = "A"
    t = np.load("truthA.npz")["ref"]
    x = {}
    for method, key in [("ordered", 3), ("nearest", 0), ("forest", 2)]:
        surfaces = np.load(f"stackA{key}.npz")["x"]
        for i in range(7):
            j = choice(surfaces, (120, 144), t[i, 120, 144])
            assert j >= 0
            x[i, method, "raw"] = surfaces[j]
            x[i, method, "refined"] = refine(surfaces[j], site)
    del surfaces
    u, v = np.indices(t.shape[1:])
    selected = []
    entries = []
    for stage in ["raw", "refined"]:
        for i in range(7):
            valid = np.isfinite(t[i]) & (t[i] >= 6) & (t[i] < 570)
            for mode in ["ordered", "nearest", "forest"]:
                z = x[i, mode, stage]
                valid &= np.isfinite(z) & (z >= 6) & (z < 570)
            for mode in ["released", "ordered", "nearest", "forest"]:
                z = t[i] if mode == "released" else x[i, mode, stage]
                selected.append(
                    np.stack([4 * u[valid], 4 * v[valid], z[valid]], 1).astype("f")
                )
                entries.append((stage, i + 39, mode, int(valid.sum())))
    coords = np.concatenate(selected)
    y = np.empty((len(coords), 13), "f")
    for row in range(0, 960, 96):
        ix = (coords[:, 0] >= row) & (coords[:, 0] < row + 96)
        vals = coords[ix].copy()
        vals[:, 0] -= row
        a = slab(site, row, row + 96)[::4, ::4, :].copy()
        vals[:, :2] /= 4
        for d in range(-6, 7):
            ij = vals.copy()
            ij[:, 2] += d
            y[ix, d + 6] = nd.map_coordinates(a, ij.T, order=1, output="f")
    split = np.split(y, np.cumsum([e[-1] for e in entries])[:-1])
    rows = []
    for keys, ct in zip(entries, split):
        stage, w, m, n = keys
        if m == "released":
            gt = ct
            continue
        rows.append(
            dict(
                stage=stage,
                winding=w,
                method=m,
                positions=n,
                ct_RMS=float(np.mean((gt - ct) ** 2) ** 0.5),
                corr=float(np.corrcoef(gt.ravel(), ct.ravel())[0, 1]),
            )
        )
    with open("ct_scores.csv", "w", newline="") as f:
        z = csv.DictWriter(f, fieldnames=list(rows[0]))
        z.writeheader()
        z.writerows(rows)
    for stage in ["raw", "refined"]:
        for m in ["nearest", "ordered", "forest"]:
            g = [row for row in rows if row["stage"] == stage and row["method"] == m]
            print(
                stage,
                m,
                sum(r["positions"] for r in g),
                np.mean([r["ct_RMS"] for r in g]),
                np.mean([r["corr"] for r in g]),
            )


if __name__ == "__main__":
    run()
