"""Score a fixed-coverage replacement against original forest and shift-only control.
Use the disjoint owner region for each fresh field. Never count guide pixels."""

from stitch import *
from repair import anchors


def scores(s):
    file = work / (s + "guided.npz")
    if not file.is_file():
        from bench import evaluate

        evaluate(s)
    a = np.load(file)
    t = a["ref"].astype(float)
    if s.startswith("R"):
        from truth import readsite

        t = np.stack([readsite(s, w, 6) for w in range(39, 46)])
        use = np.zeros(t.shape[1:], bool)
        use[crop(s)] = True
        t[:, ~use] = np.nan
    else:
        t = np.load(Path(os.environ.get("STACK_RUN", ".")) / f"truth{s}.npz")[
            "ref"
        ].astype(float)
    pre, shift, wide, field = a["x"].transpose(1, 0, 2, 3)
    repaired = np.where(np.isfinite(pre), wide, np.nan)
    fixed = np.stack([pre, shift, repaired])
    assert np.array_equal(np.isfinite(pre), np.isfinite(repaired))
    pts = anchors(t.shape[1:])
    t[:, *pts.T] = np.nan
    rows = []
    for j in range(len(t)):
        e = abs(fixed[:, j] - t[j])
        changed = (repaired[j] != shift[j]) & np.isfinite(e[2])
        other = np.delete(t, j, axis=0)
        amb = np.any(abs(other - t[j]) < 10, axis=0)
        row = dict(
            site=s,
            w=j + 39,
            n=int(np.isfinite(t[j]).sum()),
            available=int(np.isfinite(e[0]).sum()),
            changed=int(changed.sum()),
            fixed=int(((e[1] > 8) & (e[2] <= 5)).sum()),
            broke=int(((e[1] <= 5) & (e[2] > 8)).sum()),
            far=int((~amb & np.isfinite(e[0])).sum()),
        )
        for k, v in zip(["v4", "offset", "v5"], e):
            row.update(
                {
                    k + "_" + label: int(q.sum())
                    for label, q in [
                        ("hit", v <= 5),
                        ("bad", v > 8),
                        ("bad16", v > 16),
                        ("far_bad", (v > 8) & ~amb),
                        ("far_hit", (v <= 5) & ~amb),
                    ]
                }
            )
        rows.append(row)
    table(out / ("paired_" + s + ".csv"), rows)
    return rows


def summary(sites):
    allrows = []
    for s in sites:
        with (out / ("paired_" + s + ".csv")).open() as f:
            allrows.extend(list(csv.DictReader(f)))

    def pool(label, r):
        return {
            "group": label,
            **{k: sum(int(x[k]) for x in r) for k in list(r[0])[2:]},
        }

    tot = [pool(s, [x for x in allrows if x["site"] == s]) for s in sites]
    for l, sel in [
        ("development", [x for x in allrows if len(x["site"]) == 1]),
        ("new", [x for x in allrows if len(x["site"]) > 1]),
    ]:
        if sel:
            tot.append(pool(l, sel))
    table(out / "paired.csv", tot)
    for v in tot:
        print(
            v["group"],
            *[
                v[k]
                for k in [
                    "n",
                    "available",
                    "v4_hit",
                    "offset_hit",
                    "v5_hit",
                    "v4_bad",
                    "offset_bad",
                    "v5_bad",
                    "fixed",
                    "broke",
                ]
            ],
            flush=True,
        )


if __name__ == "__main__":
    import sys

    cases = list("ABCDEFG") + [name(i, j) for i in (0, 1, 2, 3, 7) for j in (0, 1)]
    for s in sys.argv[1:] or cases:
        if s.startswith("R"):
            while not (work / (s + ".npz")).exists():
                time.sleep(2)
        scores(s)
    summary(sys.argv[1:] or cases)
