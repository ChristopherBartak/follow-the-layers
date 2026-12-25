"""Review one tile using human guide depths, or run the included synthetic smoke case.
No reference geometry is read. This command never overwrites a previous export."""

from inputs import *
from repair import correction
from stack4 import extract
from scipy import ndimage as nd
import tifffile


def run(xs, s, points, pitch, target):
    org, shape, order = axes(s)
    if not len(points):
        raise ValueError("At least one valid click is required")
    t = {}
    for pt in points:
        r, c, h = (np.array(pt, dtype=float) / 4 - org)[order]
        i, j = map(int, np.rint([r / pitch, c / pitch]))
        if not (0 <= i < xs.shape[1] and 0 <= j < xs.shape[2] and 0 <= h < shape[2]):
            raise ValueError("Click outside tile")
        if (i, j) in t:
            raise ValueError("Coincident clicks")
        t[i, j] = h
    before, shift, extended, field = correction(
        xs, s, [(i, j, v) for (i, j), v in t.items()]
    )
    valid = np.isfinite(before)
    if not valid.any():
        raise ValueError("No click hit a component within six level-2 voxels")
    after = np.where(valid, extended, np.nan)
    change = valid & (after != shift)
    target.mkdir(exist_ok=False, parents=True)
    np.savez_compressed(
        target / "review.npz",
        v4=before,
        offset=shift,
        repaired=after,
        changes=change,
        guide_field=field,
    )
    r, c = np.indices(before.shape)
    for label, y in [("v4", before), ("offset", shift), ("repair", after)]:
        # Block all edges with a jump above eight depth voxels in the native preview.
        unsafe = np.zeros(y.shape, bool)
        for axis in (0, 1):
            jump = abs(np.diff(y, axis=axis)) > 8
            for side in (0, 1):
                sl = [slice(None)] * 2
                sl[axis] = slice(side, side + jump.shape[axis])
                unsafe[tuple(sl)] |= jump
        v = valid & ~unsafe & (y >= 0) & (y < shape[2])
        if not v.any():
            continue
        cloud = (
            np.stack([r * pitch, c * pitch, y], -1)[..., np.argsort(order)] + org
        ) * 4.0
        folder = target / (label + ".tifxyz")
        folder.mkdir()
        for i, k in enumerate("xyz"):
            tifffile.imwrite(
                folder / (k + ".tif"),
                np.where(v, cloud[..., i], -1).astype("f"),
                compression="deflate",
            )
        (folder / "meta.json").write_text(
            json.dumps(
                dict(
                    uuid=label,
                    type="seg",
                    format="tifxyz",
                    scale=[1 / (4 * pitch)] * 2,
                    bbox=[cloud[v].min(0).tolist(), cloud[v].max(0).tolist()],
                )
            )
        )
    stats = dict(original=int(valid.sum()), changed=int(change.sum()), clicks=len(t))
    (target / "stats.json").write_text(json.dumps(stats))
    return stats


def smoke(target):
    # A synthetic switch between two parallel ridges spreads into the region between clicks.
    n = 96
    r, c = np.indices((n, n))
    x = np.full((9, n, n), np.nan, "f")
    for i in range(9):
        x[i] = 60 + 15 * i + 0.08 * c + 0.06 * r
    error = (r >= 38) & (r < 62) & (c >= 35) & (c < 65)
    x[4, error] += 15
    x[5, error] -= 15
    org, _, _ = axes("R40")
    clicks = [
        list(4 * (org + [6 * j, float(120 + 0.08 * j + 0.06 * i), 6 * i]))
        for i, j in [(16, 16), (80, 16), (16, 80), (80, 80), (48, 20), (48, 76)]
    ]
    stats = run(x, "R40", clicks, 6, target)
    q = np.load(target / "review.npz")
    assert (
        np.all(~q["changes"] | error)
        and np.sum(q["changes"]) == 662
        and np.nanmax(abs(q["repaired"] - 120 - 0.08 * c - 0.06 * r)[q["changes"]])
        < 0.001
    )
    print("Synthetic 720-point switch. Unrepaired 58. No clean edits.", stats)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--tile", choices=[name(i, j) for i, j in np.ndindex(8, 2)])
    p.add_argument(
        "--xyz", nargs=3, action="append", type=float, metavar=("X", "Y", "Z")
    )
    p.add_argument("--fetch", action="store_true")
    a = p.parse_args()
    if a.smoke:
        smoke(a.out)
    else:
        if not a.tile or not a.xyz:
            p.error("Specify a tile and one or more --xyz X Y Z positions")
        f = Path("run") / (a.tile + ".npz")
        if f.exists():
            xs = np.load(f)["x"].astype("f") / 2
            xs[xs < 0] = np.nan
        else:
            if a.fetch:
                with ThreadPoolExecutor(6) as ex:
                    list(ex.map(get, keys(a.tile)))
            xs = extract(sample(a.tile, 6))
        print(run(xs, a.tile, a.xyz, 6, a.out))
