"""Synthetic controls. No papyrus downloads required."""

import numpy as np
from stack4 import extract
from flatten import flatten
from patch import refine


def check():
    a = np.zeros((38, 52, 90), "u1")
    z, u = np.indices(a.shape[:2])
    y = 14 + np.floor(u * 0.52 + np.sin(z * 0.2) * 2).astype(int)
    for h in [0, 14, 28]:
        for d in [-1, 0, 1]:
            a[z, u, y + h + d] = 255
    a[17:19, 19:30] = 0
    out = extract(a)
    assert len(out) == 3
    for x in out:
        h = np.nanmedian(x - y)
        assert h in [0, 14, 28] and np.nanmax(abs(x - y - h)) < 1.0e-5
        assert np.isnan(x[17:19, 19:30]).all()
        f = refine(x, "A")
        assert np.isfinite(f).all()
        Y, X, r = flatten(f)
        assert r["orientation_failures"] == 0 and r["flattened"] < r["orthographic"]
    assert len(extract(a * 0)) == 0
    print(
        "PASS: three separated oblique sheets, hidden stripe, interpolation, stretch, positive area and empty input"
    )


if __name__ == "__main__":
    check()
