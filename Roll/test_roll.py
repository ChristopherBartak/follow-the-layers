"""Run offline. Generate temporary data, never load or publish scan imagery."""

import tempfile, os
from pathlib import Path
import numpy as np
from trace import smoke
from native import uv
from stitch import join, split, read
from paint import mapper
from stack4 import extract


def test():
    with tempfile.TemporaryDirectory() as name:
        os.chdir(name)
        Path("run").mkdir()
        smoke(Path("trial"))
        # Two exact overlaps. Two coherent sheets should survive a tile join independently.
        a = np.zeros((160, 160, 80), "u1")
        a[:, :, 18:21] = 255
        a[:, :, 44:47] = 255
        x = extract(a)
        assert len(x) == 2
        for s in ["R00", "R01"]:
            np.savez_compressed("run/" + s + ".npz", x=(x * 2).astype("i2"))
        groups, edges = join(["R00", "R01"])
        assert (
            len(groups) == 2
            and len(edges) == 2
            and all(e["action"] == "join" for e in edges)
        )
        for g in groups:
            [(lo, d, m)] = list(split(g))
            assert m.sum() == 144 * 287 and (lo == 0).all()
            xyz, metric, Y, X = uv(d, m)
            assert metric["orientation_failures"] == 0 and metric["flattened"] < 1e-6
        # A jump in a shared overlap must block that correspondence.
        x[0, 5:7, 4:8] += 12
        np.savez_compressed("run/R01.npz", x=(x * 2).astype("i2"))
        read.cache_clear()
        groups, edges = join(["R00", "R01"])
        assert len(groups) == 3 and [e["action"] for e in edges].count("weak") == 1
        fn = mapper()
        y, z = np.indices((2, 2), dtype="f") * 6
        t = np.arange(36, dtype="u1")
        img = np.zeros((6, 6), "u1")
        mask = img.copy()
        args = [np.array([0], dtype="i"), y, z, t, img, mask]
        n = fn(1, 2, 6, 6, *[a.ctypes.data for a in args])
        assert n == 0 and mask.all() and np.array_equal(img.ravel(), t)
        print(
            "PASS. Independent parallel sheets, exact overlap, unique ownership, refused conflict, UV and raster checks."
        )


if __name__ == "__main__":
    test()
