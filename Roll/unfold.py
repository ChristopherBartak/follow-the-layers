"""Build flattenings for every accepted component. Record failures without silently shrinking denominators."""

from stitch import *
from flatten import flatten


def batch(root, base):
    rows = list(csv.DictReader((root / "sheets.csv").open()))
    base.mkdir(exist_ok=True, parents=True)
    for n, row in enumerate(rows):
        key = row["id"]
        q = base / (key + ".npz")
        lo, d, m = loadmesh(root / "sheets" / (key + ".npz"))
        try:
            dep = np.where(d < 0, np.nan, d.astype("f") * 0.5 - 2)
            if not q.exists():
                Y, X, stats = flatten(dep * (4 / 6))
                np.savez_compressed(
                    q, Y=Y.astype("f"), X=X.astype("f"), stats=json.dumps(stats)
                )
            else:
                stats = json.loads(str(np.load(q)["stats"]))
            row.update(stats)
        except ValueError as e:
            row.update(
                orthographic="", flattened="", min_det="", orientation_failures=-1
            )
        if n % 100 == 0:
            print(n, flush=True)
    table(root / "flatten.csv", rows)
    print(
        "done",
        len(rows),
        sum(int(r["quads"]) for r in rows if r["orientation_failures"] == 0) * area,
    )


if __name__ == "__main__":
    import sys

    batch(
        Path(sys.argv[1]) if len(sys.argv) > 1 else out,
        Path(sys.argv[2]) if len(sys.argv) > 2 else work / "uv",
    )
