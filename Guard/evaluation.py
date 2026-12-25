"""Matched comparisons on all covered points; include failures and record unavailable cases."""

from assess import fields
from guard import *
from repair import anchors
from stitch import crop, table
from pathlib import Path
from fresh import register
import sys, os


def holdout():
    for s in ["W4416", "E4416", "W1344", "E1344", "W6336", "E6336"]:
        with np.load(
            Path(os.environ.get("GUARD_FIELDS", "work")) / (s + "guided.npz")
        ) as f:
            yield "new139", s, f["x"], f["ref"]


def score(fields):
    rows = []
    for group, s, obs, truth in fields:
        for w, (t, (raw, shift, wide, field)) in enumerate(zip(truth, obs), 39):
            mask = np.isfinite(t)
            if s.startswith("R"):
                sel = np.zeros_like(mask)
                sel[crop(s)] = True
                mask &= sel
            # Exclude all overlap with prior 139 study boxes, including a lower edge of D.
            if group == "new139":
                if s == "W4416":
                    mask[:32, :] = False
                if s.startswith("E"):
                    mask[:, 128:] = False
                if s.startswith("W"):
                    mask[:, 128:] = False
            mask[tuple(anchors(t.shape).T)] = False
            use = mask & np.isfinite(shift)
            new = protected(shift, wide, field)
            v5 = np.where(np.isfinite(shift), wide, np.nan)
            err = abs(shift - t)
            for label, p in [
                ("forest", raw),
                ("offset", shift),
                ("v5", v5),
                ("guard", new),
            ]:
                assert np.array_equal(np.isfinite(p), np.isfinite(shift))
                e = abs(p - t)

                def n(test):
                    return int((test & use).sum())

                res = dict(
                    group=group,
                    s=s,
                    w=w,
                    method=label,
                    n=int(mask.sum()),
                    covered=int(use.sum()),
                    hit=n(e <= 5),
                    major=n(e > 8),
                    large=n(e > 16),
                    fixed=n((err > 8) & (e <= 5)),
                    broke=n((err <= 5) & (e > 8)),
                    changed=n(p != shift),
                    edges=0,
                    jumps=0,
                )
                for axis in [0, 1]:
                    good = (
                        (abs(np.diff(t, axis=axis)) <= 4)
                        & (np.diff(use.astype(int), axis=axis) == 0)
                        & np.take(use, range(use.shape[axis] - 1), axis=axis)
                    )
                    res["edges"] += int(good.sum())
                    res["jumps"] += int((good & (abs(np.diff(p, axis=axis)) > 8)).sum())
                rows.append(res)
    return rows


def run():
    from itertools import chain

    rows = score(
        holdout() if "--fresh-only" in sys.argv else chain(fields(), holdout())
    )

    def group(k):
        items = []
        for values in sorted(set(tuple(row[a] for a in k) for row in rows)):
            subset = [r for r in rows if tuple(r[a] for a in k) == values]
            items.append(
                {
                    **dict(zip(k, values)),
                    **{m: sum(r[m] for r in subset) for m in list(rows[0])[4:]},
                }
            )
        return items

    p = Path("Private/Guard")
    p.mkdir(parents=True, exist_ok=True)
    table(p / "windings.csv", rows)
    table(p / "sites.csv", group(["group", "s", "method"]))
    table(p / "summary.csv", group(["group", "method"]))


if __name__ == "__main__":
    run()
