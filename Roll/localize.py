"""Existing ink maps. Hold one transverse coordinate pair fixed and compare recovered depths."""

from stitch import *
from transfer4 import locations, ap
from repair import anchors


def run():
    data = locations(Path(os.environ.get("STROKE_WORK", "stroke_work")))
    results = []
    rows = []
    for s in list("ABCDEFG") + [name(i, j) for i in (0, 1, 2, 3, 7) for j in (0, 1)]:
        org, shape, order = axes(s)
        isnew = s.startswith("R")
        stride = 6 if isnew else 4
        a = np.load(work / (s + "guided.npz"))["x"]
        ys = anchors(a.shape[-2:])
        use = np.ones(a.shape[-2:], bool)
        if isnew:
            use[:] = False
            use[crop(s)] = True
        use[tuple(ys.T)] = False
        for w, x in data.items():
            coord = (x[:, :3] - org)[:, order]
            keep = (
                (coord >= 0)
                & (coord < shape - [(stride + 1) // 2, (stride + 1) // 2, 0])
            ).all(1)
            if not keep.any():
                continue
            v = coord[keep]
            ij = np.rint(v[:, :2] / stride).astype(int)
            take = use[tuple(ij.T)]
            if not take.any():
                continue
            obs = x[keep][take]
            z = a[w - 39, :3][:, *ij[take].T].copy()
            z[2, ~np.isfinite(z[0])] = np.nan
            results.append(("new" if isnew else "dev", s, obs, np.abs(z - v[take, 2])))
    for sub in ["dev", "new", *sorted(set(q[1] for q in results))]:
        xp = [(x, err) for g, s, x, err in results if sub in [g, s]]
        if not xp:
            continue
        x = np.vstack([u for u, e in xp])
        a = np.hstack([e for u, e in xp])
        for label, e in zip(["base", "shift", "repair"], a):
            if x[:, 4].sum() == 0:
                continue
            rows.append(
                dict(
                    group=sub,
                    method=label,
                    pos=int(x[:, 4].sum()),
                    recovered=int(x[e <= 5, 4].sum()),
                    major=int(x[e > 8, 4].sum()),
                    unavailable=int(x[~np.isfinite(e), 4].sum()),
                    local_primary=ap(x, 5, e <= 5),
                    local_concord=ap(x, 7, e <= 5),
                )
            )
    table(out / "ink_transfer.csv", rows)
    print(rows[:6])


if __name__ == "__main__":
    run()
