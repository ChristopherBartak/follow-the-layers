"""Compare three component builders and guided repairs over all seven reference windings in R31."""

from stitch import *
from repair import anchors, correction
from stack4 import extract
from truth import readsite


def main():
    import sys

    if "--fetch" in sys.argv:
        files = keys("R31") + [
            manifest["xyz"][str(w)] + k + ".tif" for w in range(39, 46) for k in "xyz"
        ]
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(get, files))
    s = "R31"
    a = sample(s, 6)
    refs = [readsite(s, w, 6) for w in range(39, 46)]
    rows = []
    for mode in [2, 0, 3]:
        xs = extract(a, mode)
        for w, t in enumerate(refs, 39):
            rc = anchors(t.shape)
            clicks = [
                (i, j, float(np.float32(t[i, j])))
                for i, j in rc
                if np.isfinite(t[i, j])
            ]
            raw, off, wide, _ = correction(xs, s, clicks)
            mask = np.zeros(t.shape, bool)
            mask[crop(s)] = True
            mask[tuple(rc.T)] = False
            for method, y in zip(
                ["raw", "offset", "repair"],
                [raw, off, np.where(np.isfinite(raw), wide, np.nan)],
            ):
                e = abs(y[mask] - t[mask])
                rows.append(
                    dict(
                        builder=mode,
                        method=method,
                        w=w,
                        reference=int(np.isfinite(t[mask]).sum()),
                        covered=int(np.isfinite(e).sum()),
                        hits=int((e <= 5).sum()),
                        major=int((e > 8).sum()),
                    )
                )
        table(Path("comparison.csv"), rows)
        print(mode, flush=True)


if __name__ == "__main__":
    main()
