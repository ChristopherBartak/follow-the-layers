"""One-tile real-data replay with a successful and an adverse repair."""

from stitch import *
from inputs import get
from repair import anchors
from stack4 import extract
from trace import run
from truth import readsite
import argparse


def demo():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch public PHerc. 139 predictions and two reference meshes",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    s = "R31"
    paths = keys(s) + [
        manifest["xyz"][str(w)] + k + ".tif" for w in (39, 44) for k in "xyz"
    ]
    if args.fetch:
        with ThreadPoolExecutor(6) as ex:
            list(ex.map(get, paths))
    if not all(locate(k).exists() for k in paths):
        raise FileNotFoundError(
            "Review PHerc. 139 terms and use --fetch for the public inputs."
        )
    args.out.mkdir(exist_ok=False, parents=True)
    xs = extract(sample(s, 6))
    org, _, _ = axes(s)
    for w in [44, 39]:
        t = readsite(s, w, 6)
        rc = anchors(t.shape)
        # Only these depths ever enter the recovery routine. The dense mesh is used below for evaluation.
        pts = [
            list((org + [j * 6, float(np.float32(t[i, j])), i * 6]) * 4)
            for i, j in rc
            if np.isfinite(t[i, j])
        ]
        folder = args.out / ("R31W" + str(w))
        run(xs, s, pts, 6, folder)
        maps = np.load(folder / "review.npz")
        mask = np.zeros(t.shape, bool)
        mask[crop(s)] = True
        mask[tuple(rc.T)] = False
        print("R31 W" + str(w), len(pts), "guides")
        for key in ["v4", "offset", "repaired"]:
            err = abs(maps[key][mask] - t[mask])
            print(
                key,
                int((err <= 5).sum()),
                "within 5,",
                int((err > 8).sum()),
                "beyond 8",
            )


if __name__ == "__main__":
    demo()
