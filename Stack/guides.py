"""Estimate unwrapped sheet identity with a sparse grid of guide clicks. Diagnostic only."""

import numpy as np, csv
from measure import choice
from transfer4 import locations, axes, ap
from pathlib import Path
import os


def plan(xs, t, rc):
    rows, cols = t.shape
    d = np.array([rows, cols]) / 4
    guides = np.array(
        [
            np.rint([(i + 1) * d[0], (j + 1) * d[1]]).astype(int)
            for i, j in np.ndindex(3, 3)
        ]
    )
    seeds = [choice(xs, tuple(p), t[tuple(p)]) for p in guides]
    # Available labels are propagated only through the component returned from that click.
    buf = np.full(len(rc), np.nan)
    votes = np.zeros(len(rc))
    nearest = np.full(len(rc), np.inf)
    k = np.full(len(rc), -1)
    for j in set(seeds):
        if j < 0:
            continue
        points = guides[np.array(seeds) == j]
        dist = np.minimum.reduce([np.linalg.norm((rc - p) / d, axis=1) for p in points])
        v = xs[j, rc[:, 0], rc[:, 1]]
        isbetter = np.isfinite(v) & (
            (dist < nearest) | ((dist == nearest) & (len(points) > votes))
        )
        buf[isbetter] = v[isbetter]
        votes[isbetter] = len(points)
        nearest[isbetter] = dist[isbetter]
        k[isbetter] = j
    return buf, k, seeds


def run():
    data = locations(Path(os.environ.get("STROKE_WORK", "../Concord/stroke_work")))
    allrows = []
    rows = []
    for s in "ABCDEFG":
        origin, size, order = axes(s)
        truth = np.load(f"truth{s}.npz")["ref"]
        for mode in [0, 3, 2]:
            xs = np.load(f"stack{s}{mode}.npz")["x"]
            for i, t in enumerate(truth):
                rc = np.indices(t.shape).reshape(2, -1).T
                z, j, seq = plan(xs, t, rc)
                z = z.reshape(t.shape)
                j = j.reshape(t.shape)
                for p, q in np.ndindex(3, 3):
                    z[(p + 1) * t.shape[0] // 4, (q + 1) * t.shape[1] // 4] = np.nan
                e = abs(z - t)
                rows.append(
                    dict(
                        site=s,
                        mode=mode,
                        w=i + 39,
                        n=int(np.isfinite(t).sum()),
                        hits=int((e <= 5).sum()),
                        measured=int(np.isfinite(e).sum()),
                        tail=int((e > 8).sum()),
                        parts=len(set(seq) - {-1}),
                    )
                )
                if i + 39 not in data:
                    continue
                u = data[i + 39]
                v = (u[:, :3] - origin)[:, order]
                take = ((v >= 0) & (v < size - [3, 3, 0])).all(1)
                if take.any():
                    pos = v[take]
                    ij = np.rint(pos[:, :2] / 4).astype(int)
                    y = z[tuple(ij.T)]
                    allrows.append((s, mode, u[take], abs(y - pos[:, 2])))

    def save(n, items):
        with open(n, "w", newline="") as f:
            z = csv.DictWriter(f, fieldnames=list(items[0]))
            z.writeheader()
            z.writerows(items)

    save("guided_windows.csv", rows)
    summary = []
    for subset in [*"ABCDEFG", "BCDE", "FG", "BCDEFG", "ABCDEFG"]:
        for mode in [0, 3, 2]:
            k = [r for r in rows if r["site"] in subset and r["mode"] == mode]
            tot = lambda a: sum(r[a] for r in k)
            x = np.vstack([v for s, m, v, e in allrows if s in subset and m == mode])
            e = np.concatenate(
                [e for s, m, v, e in allrows if s in subset and m == mode]
            )
            r = dict(
                group=subset,
                mode=mode,
                hits=tot("hits"),
                reference=tot("n"),
                hit_rate=tot("hits") / tot("n"),
                precision=tot("hits") / max(1, tot("measured")),
                tail=tot("tail") / max(1, tot("measured")),
                ink=int(x[:, 4].sum()),
                located=int(x[e <= 5, 4].sum()),
                wrong8=int(x[e > 8, 4].sum()),
                missing=int(x[~np.isfinite(e), 4].sum()),
                primary_located=ap(x, 5, e <= 5),
                concord4_located=ap(x, 7, e <= 5),
            )
            summary.append(r)
            print(
                subset,
                mode,
                *(
                    round(r[k], 3)
                    for k in [
                        "hit_rate",
                        "precision",
                        "tail",
                        "ink",
                        "located",
                        "primary_located",
                        "concord4_located",
                    ]
                ),
            )
    save("guided.csv", summary)


if __name__ == "__main__":
    run()
