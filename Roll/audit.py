"""Independently reconstruct measured geometry. Inspect connectivity, repeats, and matched support."""

from identity import refs
from repair import anchors
from stitch import *


def audit(root, ct):
    rows = list(csv.DictReader((root / "sheets.csv").open()))
    n = 0
    total = core = stable = accepted = 0
    keys = []
    ids = {}
    observed = 0
    conflicts = 0
    if ct:
        ids = {
            r["id"]: int(r["w"]) - 39
            for r in csv.DictReader((root / "identity.csv").open())
        }
        label = refs()
        click = np.zeros(label.shape[1:], bool)
        for a, b in np.ndindex(8, 2):
            click[tuple((anchors((160, 160)) + start(name(a, b))).T)] = True
        refseen = np.zeros_like(label, dtype="u1")
        kk = np.sort(
            np.concatenate(
                [np.load(p)["k"] for p in sorted((work / "bands").glob("*.npz"))]
            )
        )
    report = []
    for row in rows:
        key = row["id"]
        lo, d, m = loadmesh(root / "sheets" / (key + ".npz"))
        assert nd.label(m)[1] == 1 and not (m & ~faces(d)).any()
        assert m.sum() == int(row["quads"])
        total += m.sum()
        core += nd.binary_erosion(m, np.ones((3, 3))).sum()
        i, j = np.where(m)
        y = i + lo[0]
        x = j + lo[1]
        k = ((y * 288 + x) * 3000 + d[i, j]).astype("i")
        keys.append(k)
        if ct:
            sampled = kk[np.minimum(len(kk) - 1, np.searchsorted(kk, k))] == k
            observed += sampled.sum()
            if key in ids:
                w = ids[key]
                ok = np.ones(len(i), bool)
                unique = ok.copy()
                for a, b in np.ndindex(2, 2):
                    depths = d[i + a, j + b] * 0.5 - 2
                    e = abs(label[:, y + a, x + b] - depths)
                    ok &= ~click[y + a, x + b] & (e[w] <= 5)
                    unique &= (e <= 8).sum(0) == 1
                accepted += ok.sum()
                refseen[w, y, x] |= (
                    ok.astype("u1")
                    + 2 * (ok & sampled).astype("u1")
                    + 4 * (ok & unique).astype("u1")
                    + 8 * (ok & unique & sampled).astype("u1")
                )
                report.append(
                    dict(
                        id=key,
                        w=w + 39,
                        all5=int(ok.sum()),
                        exclusive=int((ok & unique).sum()),
                        all5_ct=int((ok & sampled).sum()),
                        exclusive_ct=int((ok & unique & sampled).sum()),
                    )
                )
    allkeys = np.concatenate(keys)
    allkeys.sort()
    assert np.count_nonzero(np.diff(allkeys) == 0) == 0
    flat = list(csv.DictReader((root / "flatten.csv").open()))
    valid = [r for r in flat if r["orientation_failures"] == "0"]

    def mean(k):
        return float(
            np.average(
                [float(r[k]) for r in valid], weights=[int(r["quads"]) for r in valid]
            )
        )

    links = list(csv.DictReader((root / "links.csv").open()))
    obj = dict(
        pieces=len(rows),
        anchors_unique=True,
        quads=int(total),
        core=int(core),
        area_cm2=float(total * area),
        core_cm2=float(core * area),
        largest=float(rows[0]["cm2"]),
        longest_mm=max(float(r["zspan_mm"]) for r in rows),
        links=len(links),
        joins=sum(r["action"] == "join" for r in links),
        flattened=len(valid),
        uv_quads=sum(int(r["quads"]) for r in valid),
        ortho=mean("orthographic"),
        uv=mean("flattened"),
        over1=sum(float(r["cm2"]) >= 1 for r in rows),
        area_over1=sum(float(r["cm2"]) for r in rows if float(r["cm2"]) >= 1),
    )
    if ct:
        table(root / "reference_support.csv", report)
        support = {
            k: int(np.count_nonzero(refseen & (1 << b)))
            for b, k in enumerate(("all5", "all5_ct", "exclusive", "exclusive_ct"))
        }
        obj.update(
            **support,
            matched_before_dedup=int(accepted),
            ct=int(observed),
            ct_cm2=float(area * observed),
        )
        assert accepted == sum(
            int(r["one_all5"]) for r in csv.DictReader((root / "identity.csv").open())
        )
        assert observed == sum(
            int(r["observed"]) for r in csv.DictReader((root / "ct.csv").open())
        )
    (root / "audit.json").write_text(json.dumps(obj, indent=2))
    print(obj, flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        audit(out, True)
    else:
        audit(Path(sys.argv[1]), False)
