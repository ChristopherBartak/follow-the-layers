"""Build candidate surfaces, sample their CT and score them against an independent input channel."""

import argparse
from store4 import *
from stack4 import extract
from xray import ckeys, renderdemo
from patch import refine
from flatten import export


def inputs(sites_used, ref, ct):
    kk = set(k for s in sites_used for k in keys(s))
    if ref:
        kk.update(v + n + ".tif" for v in manifest["xyz"].values() for n in "xyz")
    if ct:
        kk.update(ckeys("A"))
    return sorted(kk)


def verify(kk):
    files = json.loads((here / "data.json").read_text())
    for key in kk:
        n, h = files[key]
        p = path(key)
        if (
            not p.is_file()
            or p.stat().st_size != n
            or hashlib.sha256(p.read_bytes()).hexdigest() != h
        ):
            raise ValueError(f"Absent or changed input {key}. Check cache and --fetch.")
    print("Verified", len(kk), "source objects.", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--site", default="A", choices=list(sites))
    p.add_argument(
        "--benchmark",
        action="store_true",
        help="all seven sites, all methods and mesh comparisons",
    )
    p.add_argument(
        "--render",
        action="store_true",
        help="show four examples in A, real CT required",
    )
    p.add_argument("--check", action="store_true", help="verify inputs only")
    p.add_argument("--top", default=4, type=int)
    args = p.parse_args()
    if args.render and not args.benchmark and args.site != "A":
        p.error("the rendered demo uses A")
    selection = list(sites) if args.benchmark else [args.site]
    kk = inputs(selection, args.benchmark or args.render, args.render)
    if args.fetch:
        fetch(kk)
    verify(kk)
    if args.check:
        return
    for s in selection:
        a = sample(s)
        for m in [0, 3, 2] if args.benchmark else [2]:
            result = Path(f"stack{s}{m}.npz")
            if result.exists():
                raise FileExistsError(
                    "Start in a fresh work folder to avoid stale results"
                )
            x = extract(a, m)
            np.savez_compressed(result, x=x)
            print(s, m, len(x), "components", flush=True)
            if m == 2:
                for j, y in enumerate(x[: args.top]):
                    try:
                        export(s, refine(y, s), Path("surfaces") / f"{s}{j}.tifxyz")
                    except ValueError as e:
                        print("Withheld export", s, j, str(e))
            del x
        del a
    if args.benchmark or args.render:
        from truth import readsite

        for s in selection:
            np.savez_compressed(
                f"truth{s}.npz", ref=np.stack([readsite(s, w) for w in range(39, 46)])
            )
    if args.benchmark:
        from measure import evaluate, report
        import csv

        rows = [r for s in selection for r in evaluate(s)]
        with open("metrics.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        Path("results.json").write_text(json.dumps(report(rows), indent=2))
    if args.render:
        if not args.benchmark:
            np.savez_compressed("stackA3.npz", x=extract(sample("A"), 3))
        demo = Path("demo")
        demo.mkdir(exist_ok=True)
        for j in range(4):
            renderdemo("A", j, demo)
        from gallery import build

        build(demo, demo)
        if args.benchmark:
            from ct_compare import run

            run()


if __name__ == "__main__":
    main()
