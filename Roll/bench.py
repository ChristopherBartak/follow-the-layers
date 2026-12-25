from stitch import *
from repair import correction, anchors
from truth import readsite


def evaluate(s):
    if s.startswith("R"):
        xs = read(s).astype("f") * 0.5
        xs[xs < 0] = np.nan
        refs = np.stack([readsite(s, w, 6) for w in range(39, 46)])
    else:
        root = Path(os.environ.get("STACK_RUN", "."))
        xs = np.load(root / f"stack{s}2.npz")["x"]
        refs = np.load(root / f"truth{s}.npz")["ref"]
    pts = anchors(refs.shape[1:])
    rows = []
    save = []
    for w, t in enumerate(refs, 39):
        clicks = [(r, c, t[r, c]) for r, c in pts if np.isfinite(t[r, c])]
        maps = correction(xs, s, clicks)
        save.append(maps)
        t = t.copy()
        t[tuple(pts.T)] = np.nan
        e = np.abs(np.array(maps) - t)
        good = np.isfinite(e[0]) & np.isfinite(e[2])
        same = maps[1] == maps[2]
        row = dict(
            s=s,
            w=w,
            n=int(np.isfinite(t).sum()),
            clicks=len(clicks),
            common=int(good.sum()),
        )
        for k, u in zip(["base", "shift", "v5", "field"], e):
            row.update(
                {
                    k + "_" + n: int(m.sum())
                    for n, m in [
                        ("available", np.isfinite(u)),
                        ("hits", u <= 5),
                        ("miss8", u > 8),
                        ("cm_hits", (u <= 5) & good),
                        ("cm_miss8", (u > 8) & good),
                    ]
                }
            )
        row.update(
            changed=int((good & ~same).sum()),
            fixed=int(((e[1] > 8) & (e[2] <= 5)).sum()),
            broke=int(((e[2] > 8) & (e[1] <= 5)).sum()),
        )
        rows.append(row)
    np.savez_compressed(
        work / (s + "guided.npz"), x=np.array(save, dtype="f"), ref=refs.astype("f")
    )
    table(out / ("scores_" + s + ".csv"), rows)
    sumkey = lambda k: sum(r[k] for r in rows)
    print(
        s,
        sumkey("n"),
        sumkey("common"),
        *[
            sumkey(k + "_" + f)
            for k in ["base", "shift", "v5", "field"]
            for f in ["hits", "miss8"]
        ],
        sumkey("fixed"),
        sumkey("broke"),
        flush=True,
    )


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:]:
        evaluate(s)
