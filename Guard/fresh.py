"""Six new fields. Volumes specified before scoring. No reference input to extraction."""

from inputs import *
from stack4 import extract
from truth import readsite
from repair import correction, anchors
from guard import protected
from stitch import table
from pathlib import Path
import time


def register():
    for z in [4416, 1344, 6336]:
        for side, x in [("W", 1536), ("E", 3456)]:
            sites[side + str(z)] = ([x, 2880, z], [960, 960, 1344], 0)


register()


def run(s):
    base = Path("work")
    base.mkdir(exist_ok=True)
    p = base / (s + ".npz")
    if not p.exists():
        kk = keys(s)
        with ThreadPoolExecutor(10) as ex:
            records = dict(zip(kk, ex.map(get, kk)))
        (base / (s + ".json")).write_text(json.dumps(records))
        print(s, "input", sum(x[0] for x in records.values()), flush=True)
        xs = extract(sample(s, 6))
        np.savez_compressed(p, x=np.nan_to_num(xs * 2, nan=-1).astype("i2"))
        del xs
        print(s, "grown", flush=True)
    xs = np.load(p)["x"].astype("f") / 2
    xs[xs < 0] = np.nan
    refs = np.stack([readsite(s, w, 6) for w in range(39, 46)])
    obs = []
    pts = anchors(refs.shape[1:])
    for t in refs:
        clicks = [(i, j, t[i, j]) for i, j in pts if np.isfinite(t[i, j])]
        obs.append(correction(xs, s, clicks))
    np.savez_compressed(base / (s + "guided.npz"), ref=refs, x=np.array(obs, dtype="f"))
    print(s, "references", np.isfinite(refs).sum(), flush=True)


if __name__ == "__main__":
    import sys

    files = [manifest["xyz"][str(w)] + k + ".tif" for w in range(39, 46) for k in "xyz"]
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(get, files))
    for s in sys.argv[1:]:
        run(s)
