"""Offline smoke test. No scan, reference, model weights or network calls."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Args
from layers import setup, trace, click_indices, exportmask, context, infer, caution
import json
import numpy as np
import tifffile as tif


def test():
    with TemporaryDirectory() as tmp:
        p = Path(tmp)
        volume = np.zeros((128,) * 3, "u1")
        volume[:, 59:62, :] = 160
        volume[:, 81:84, :] = 210
        origin = np.array([400, 100, 900])
        order = np.array([2, 0, 1])
        fs = np.stack([np.full((32, 32), z, dtype="f") for z in (60, 82)])
        q = dict(order=order, world_xyz=origin, ftl=fs, sf=fs)
        np.savez(p / "sheets.npz", **q)
        np.savez(p / "ct.npz", order=order, world_xyz=origin, volume=volume)
        guides = [
            (origin + [x, 60, z]).tolist() for x in (34, 66, 98) for z in (34, 66, 98)
        ]
        (p / "guides.json").write_text(json.dumps(guides))
        clicks = click_indices(q, guides)
        assert caution(q, clicks)["reason"] == "unflagged"
        assert caution(q, clicks[:2])["reason"] == "few guides"
        for bad in ([], [guides[0]] * 2, [[0, 0, 0]]):
            try:
                click_indices(q, bad)
            except ValueError:
                continue
            raise AssertionError("Expected bad guide rejection")
        j = exportmask(np.array([[5, 5, 19, 19]], float))
        np.testing.assert_equal(j, [[5, np.nan, np.nan, 19]])
        for branch in ["both", "sf", "ftl"]:
            r = p / branch
            setup(
                Args(
                    pair=p / "sheets.npz",
                    ct=p / "ct.npz",
                    out=r,
                    source=branch,
                    scale=4,
                )
            )
            trace(Args(folder=r, out=r / "out", guides=p / "guides.json"))
            depth = tif.imread(r / "out/trace.tifxyz/y.tif")
            assert depth.shape == (32, 32)
            np.testing.assert_allclose(depth, (60 + origin[1]) * 4, atol=2.1)
            assert tif.imread(r / "out/trace_depth.tif").shape == (13, 128, 128)
        assert np.isnan(infer(q, clicks, context(np.zeros_like(volume)))["trace"]).all()
        print("Offline smoke test passed")


if __name__ == "__main__":
    test()
