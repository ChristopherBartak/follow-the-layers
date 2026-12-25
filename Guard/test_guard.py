"""Offline regression checks including synthetic good and harmful changes."""

import numpy as np
from guard import protected
from operate import package, commit, export
from tempfile import TemporaryDirectory
from pathlib import Path
import tifffile as tif, json
from stack4 import extract


def run():
    empty = np.zeros((40, 40), "f") + 20
    error = empty.copy()
    error[10:15, 8:12] += 15
    # One good and one unrelated damaging proposal.
    mix = empty.copy()
    mix[24:29, 24:30] += 25
    assert np.array_equal(protected(error, mix, empty), empty)
    assert np.array_equal(protected(empty, mix, empty), empty)
    assert np.array_equal(protected(empty, empty + 10, empty), empty)
    masked = empty.copy()
    masked[:3, :] = np.nan
    assert np.array_equal(protected(masked, mix, empty), masked, equal_nan=True)
    with TemporaryDirectory() as tmp:
        base = Path(tmp)
        for axis in [0, 1]:
            k = "xy"[axis]
            origin = [31, 45, 63]
            export(base, np.array(origin), error, axis, 4, 4, k)
            xyz = np.stack(
                [tif.imread(base / (k + ".tifxyz") / (c + ".tif")) for c in "xyz"], -1
            )
            assert np.all(xyz[9, 9] == -1) and np.all(xyz[10, 9] == -1)
            assert np.all(
                xyz[5, 6]
                == (
                    np.array(origin)
                    + np.array([20, 24, 20])[np.argsort([2, 1 - axis, axis])]
                )
                * 4
            )
        from inputs import sites

        sites["test"] = ([0] * 3, [32, 32, 64], 1)
        ct = np.zeros((32, 32, 64), "u1")
        ct[:, :, 16:19] = 200
        ct[:, :, 46:49] = 222
        p = base / "demo"
        package(
            p,
            extract(ct[::2, ::2]),
            [(8, 8, 17.0)],
            [0] * 3,
            1,
            2,
            4,
            "test",
            ct.transpose(0, 2, 1),
        )
        commit(p, p / "automatic.json", base / "new")
        for token, accept in [
            ("wrong", []),
            (json.loads((p / "automatic.json").read_text())["token"], [-2]),
        ]:
            q = base / "wrong.json"
            q.write_text(json.dumps(dict(token=token, accept=accept)))
            try:
                commit(p, q, base / "no")
            except ValueError:
                pass
            else:
                raise AssertionError("invalid decisions accepted")
    print(
        "Guard, axes, jump masks, synthetic reconstruction, replay and rejection tests passed."
    )


if __name__ == "__main__":
    run()
