"""Materialize reviewable matched before, offset-only and after meshes plus exact CLI invocations."""

from stitch import *
from repair import anchors
from trace import run


def export():
    root = out / "examples"
    root.mkdir(exist_ok=True)
    cmds = []
    rows = []
    for s, w in [("R31", 44), ("R31", 39), ("R21", 40), ("R30", 44)]:
        t = np.load(work / (s + "guided.npz"))["ref"][w - 39]
        org = axes(s)[0]
        pts = [
            ((org + [j * 6, float(t[i, j]), i * 6]) * 4).tolist()
            for i, j in anchors(t.shape)
            if np.isfinite(t[i, j])
        ]
        name = s + "W" + str(w)
        if not pts:
            continue
        cmd = (
            "python trace.py --fetch --tile "
            + s
            + " --out "
            + name
            + "".join(" --xyz " + " ".join(map(str, pt)) for pt in pts)
        )
        cmds.append(cmd)
        xs = read(s).astype("f") / 2
        xs[xs < 0] = np.nan
        stats = run(xs, s, pts, 6, root / name)
        est = np.load(root / name / "review.npz")["repaired"]
        q = np.load(work / (s + "guided.npz"))["x"][w - 39]
        expect = np.where(np.isfinite(q[0]), q[2], np.nan)
        np.testing.assert_allclose(est, expect, equal_nan=True, atol=1.0e-3)
        rows.append(dict(sample=name, **stats))
    table(root / "examples.csv", rows)
    (root / "commands.txt").write_text("\n\n".join(cmds) + "\n")


if __name__ == "__main__":
    export()
