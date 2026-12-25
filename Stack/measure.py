"""Score anonymous outputs using one association click per query, equally for each method."""

from pathlib import Path
import csv, json
import numpy as np
from patch import refine, cautious


def choice(xs, rc, target):
    h = xs[:, *rc]
    if not np.isfinite(target) or not np.isfinite(h).any():
        return -1
    index = int(np.nanargmin(abs(h - target)))
    return index if abs(h[index] - target) <= 6 else -1


def evaluate(site):
    truth = np.load(f"truth{site}.npz")["ref"]
    size = truth.shape[1:]
    rows = []
    # Include every surface and nine repeatable seed locations. Report the middle seed separately.
    for mode in [0, 3, 2]:
        xs = np.load(f"stack{site}{mode}.npz")["x"]
        made = {}
        for k, t in enumerate(truth):
            known = np.isfinite(t)
            ambiguous = np.zeros_like(known)
            for h, r in enumerate(truth):
                if h != k:
                    ambiguous |= abs(r - t) < 4.0
            for i, j in np.ndindex(3, 3):
                rc = (size[0] * (i + 1) // 4, size[1] * (j + 1) // 4)
                idx = choice(xs, rc, t[rc])
                if idx not in made:
                    made[idx] = (
                        (np.full(size, np.nan),) * 2
                        if idx < 0
                        else (refine(xs[idx], site), cautious(xs[idx], site))
                    )
                y, z = made[idx]
                for stage, x in [
                    ("raw", xs[idx] if idx >= 0 else y),
                    ("refined", y),
                    ("cautious", z),
                ]:
                    e = np.abs(x - t)
                    good = e <= 5
                    rows.append(
                        dict(
                            site=site,
                            method=["nearest", "unused", "forest", "ordered"][mode],
                            stage=stage,
                            winding=39 + k,
                            seed=i * 3 + j,
                            component=idx,
                            reference=int(known.sum()),
                            overlap=int((ambiguous & known).sum()),
                            covered=int(np.isfinite(e).sum()),
                            within5=int(good.sum()),
                            within3=int((e <= 3).sum()),
                            over8=int((e > 8).sum()),
                            over15=int((e > 15).sum()),
                            separate=int((good & ~ambiguous).sum()),
                            clear_tail=int(((e > 8) & ~ambiguous).sum()),
                            median_abs=float(np.nanmedian(e))
                            if np.isfinite(e).any()
                            else "",
                            seed_depth=float(t[rc]) if np.isfinite(t[rc]) else "",
                        )
                    )
    return rows


def report(rows):
    def summarize(q):
        def count(key):
            return sum(r[key] for r in q)

        n = count("reference")
        c = count("covered")
        h = count("within5")
        return dict(
            queries=len(q),
            placed=sum(r["component"] >= 0 for r in q),
            tested=n,
            covered=c,
            within5=h,
            within3=count("within3"),
            over8=count("over8"),
            over15=count("over15"),
            hit_rate=h / n,
            coverage=c / n,
            precision=h / max(1, c),
            tail=count("over8") / max(1, c),
            separated_hit=count("separate") / max(1, n - count("overlap")),
            overlap_fraction=count("overlap") / n,
        )

    out = {}
    for sel in ["A", "B", "C", "D", "E", "F", "G", "BCDE", "FG", "BCDEFG", "ABCDEFG"]:
        for seeds in ["center", "all"]:
            for mode in ["nearest", "ordered", "forest"]:
                for stage in ["raw", "refined", "cautious"]:
                    q = [
                        r
                        for r in rows
                        if r["site"] in sel
                        and (seeds == "all" or r["seed"] == 4)
                        and r["method"] == mode
                        and r["stage"] == stage
                    ]
                    if not q:
                        continue
                    res = summarize(q)
                    name = "_".join([sel, seeds, mode, stage])
                    out[name] = res
                    if (seeds == "center" and stage == "raw") or sel in ("BCDE", "FG"):
                        print(
                            name,
                            res["placed"],
                            *[
                                round(res[v], 3)
                                for v in [
                                    "hit_rate",
                                    "coverage",
                                    "precision",
                                    "tail",
                                    "separated_hit",
                                ]
                            ],
                        )
    return out


if __name__ == "__main__":
    import sys

    rows = []
    for s in sys.argv[1:]:
        rows.extend(evaluate(s))
    with open("metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    Path("results.json").write_text(json.dumps(report(rows), indent=2))
