"""At matched support score predicted CT depth-profiles and produce real before/after sections."""

from stitch import *
from xray import slab
from repair import anchors
from PIL import Image


def compare():
    root = out / "checks"
    root.mkdir(exist_ok=True)
    a = np.load(work / "Aguided.npz")
    t = a["ref"]
    raw, cal, wide, field = a["x"].transpose(1, 0, 2, 3)
    pred = np.where(np.isfinite(raw), wide, np.nan)
    z = np.stack([raw, cal, pred, t], 1)
    n, _, h, w = z.shape
    good = (np.isfinite(z) & (z >= 7) & (z < 568)).all(1)
    good[:, *anchors((h, w)).T] = False
    gain = (abs(cal - t) > 8).astype(int) - (abs(pred - t) > 8).astype(int)
    gain[~good] = 0
    chosen = []
    for j, g in enumerate(gain):
        counts = g.sum(1)
        chosen.append(
            list(
                dict.fromkeys(
                    [120]
                    + ([int(counts.argmax())] if counts.max() > 0 else [])
                    + ([int(counts.argmin())] if counts.min() < 0 else [])
                )
            )
        )
    sums = np.zeros((n, 3, 5), float)
    views = np.zeros((n, 4, h * 4, w * 4), "u1")
    for r in range(0, h, 16):
        end = min(h, r + 16)
        block = slab("A", 4 * r, 4 * end)
        rc = np.mgrid[r * 4 : end * 4, 0 : w * 4].astype("f")
        for j in range(n):
            i, c = np.where(good[j, r:end])
            p = z[j][:, i + r, c]
            prof = []
            for k in range(4):
                y = p[k, :, None] + np.arange(-6, 7)
                iy = y.astype(int)
                f = y - iy
                prof.append(
                    block[i[:, None] * 4, c[:, None] * 4, iy] * (1 - f)
                    + block[i[:, None] * 4, c[:, None] * 4, iy + 1] * f
                )
                local = nd.map_coordinates(z[j, k], rc / 4, order=1, cval=np.nan)
                ok = np.isfinite(local)
                v = np.where(ok, np.clip(local, 0, 574), 0)
                a0 = v.astype(int)
                ix = (rc[0].astype(int) - 4 * r, rc[1].astype(int))
                views[j, k, r * 4 : end * 4] = (
                    np.where(
                        ok,
                        block[ix + (a0,)] * (1 - (v - a0))
                        + block[ix + (a0 + 1,)] * (v - a0),
                        0,
                    )
                    .round()
                    .astype("u1")
                )

            def norm(v):
                d = v - v.mean(1, keepdims=True)
                return d / np.maximum(1e-6, np.linalg.norm(d, axis=1, keepdims=True))

            target = norm(prof[3])
            for k in range(3):
                sums[j, k] += [
                    len(i),
                    (target * norm(prof[k])).sum(),
                    abs(prof[3] - prof[k]).mean(1).sum(),
                    (abs(p[3] - p[k]) <= 5).sum(),
                    (abs(p[3] - p[k]) > 8).sum(),
                ]
            for row in chosen[j]:
                if r <= row < end:
                    Image.fromarray(block[4 * (row - r)].T).save(
                        root / ("z%d.png" % row)
                    )
    rows = []
    for j, choices in enumerate(chosen):
        for k in range(4):
            Image.fromarray(views[j, k]).save(
                root / ("W%d_%d.jpg" % (39 + j, k)), quality=96
            )
            if k == 3:
                continue
            n, cor, err, hits, tail = sums[j, k]
            rows.append(
                dict(
                    w=j + 39,
                    method=["v4", "offset", "v5"][k],
                    n=int(n),
                    ncc=cor / n,
                    mae=err / n,
                    hits=int(hits),
                    major=int(tail),
                )
            )
    table(out / "profiles.csv", rows)
    (root / "tracks.json").write_text(
        json.dumps(
            [
                {
                    "w": 39 + j,
                    "cuts": [
                        dict(
                            z=i,
                            gain=int(gain[j, i].sum()),
                            paths=np.where(np.isfinite(z[j, :, i]), z[j, :, i], -1)
                            .round(2)
                            .astype(float)
                            .tolist(),
                        )
                        for i in choices
                    ],
                }
                for j, choices in enumerate(chosen)
            ]
        )
    )
    print(sums.sum(0), flush=True)


if __name__ == "__main__":
    compare()
