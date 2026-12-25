"""Check actual multi-tile output. Only sparse, unambiguous guide positions establish an ID.
All withheld four-corner matches are scored against a single winding per component."""

from stitch import *
from repair import anchors
from truth import readsite


def refs():
    f = work / "allref.npz"
    if f.exists():
        return np.load(f)["ref"]
    ref = np.full((7, 1056, 288), np.nan, "f")
    for i, j in np.ndindex(8, 2):
        s = name(i, j)
        p = work / (s + "guided.npz")
        if p.exists():
            t = np.load(p)["ref"]
        else:
            t = np.stack([readsite(s, w, 6) for w in range(39, 46)])
        r, c = start(s)
        ref[:, r : r + 160, c : c + 160] = t
    np.savez_compressed(f, ref=ref)
    return ref


def assess():
    ref = refs()
    click = np.zeros(ref.shape[1:], bool)
    trace = np.full(click.shape, -1, "i2")
    for i, j in np.ndindex(8, 2):
        s = name(i, j)
        y, x = start(s)
        click[tuple((anchors((160, 160)) + [y, x]).T)] = True
        r, c = crop(s)
        trace[y + r.start : y + r.stop, x + c.start : x + c.stop] = i * 2 + j
    rows = []
    detail = []
    for row in csv.DictReader((out / "sheets.csv").open()):
        lo, d, m = loadmesh(out / "sheets" / (row["id"] + ".npz"))
        r, c = lo
        h, w = d.shape
        u = d * 0.5 - 2.0
        cs = click[r : r + h, c : c + w]
        y, x = np.where(cs & (d >= 0))
        if not len(y):
            continue
        err = abs(ref[:, y + r, x + c] - u[y, x])
        win = np.nan_to_num(err, nan=10000).argmin(0)
        accept = ((err <= 8).sum(0) == 1) & ((err <= 5).sum(0) == 1)
        if not accept.any():
            continue
        tile = trace[y[accept] + r, x[accept] + c]
        votes = np.bincount(win[accept], minlength=7)
        if (votes == votes.max()).sum() != 1 or votes.max() < 2:
            continue
        global_id = int(votes.argmax())
        test = m & ~(cs[1:, 1:] | cs[:-1, 1:] | cs[1:, :-1] | cs[:-1, :-1])
        i, j = np.nonzero(test)
        which = trace[i + r, j + c]
        local = np.full(len(i), global_id, "i")
        for z in np.unique(tile):
            counts = np.bincount(win[accept][tile == z], minlength=7)
            if (counts == counts.max()).sum() == 1 and counts.max() >= 2:
                local[which == z] = counts.argmax()
        one = dict(
            id=row["id"],
            w=global_id + 39,
            votes=int(votes.sum()),
            others=int(votes.sum() - votes.max()),
            test=len(i),
            switched=int((local != global_id).sum()),
        )
        for label, k in [("one", global_id), ("split", local)]:
            v = np.stack(
                [
                    abs(ref[k, i + r + a, j + c + b] - u[i + a, j + b])
                    for a, b in np.ndindex(2, 2)
                ]
            )
            ok = np.isfinite(v).all(0)
            one.update(
                {
                    label + "_scored": int(ok.sum()),
                    label + "_all5": int((v <= 5).all(0).sum()),
                    label + "_any8": int(((v > 8).any(0) & ok).sum()),
                }
            )
        rows.append(one)
    table(out / "identity.csv", rows)
    print(len(rows), {k: sum(v[k] for v in rows) for k in list(rows[0])[2:]})


if __name__ == "__main__":
    assess()
