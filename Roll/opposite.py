"""Replicate the scan without overlap in a second depth range. Run in its own subdirectory."""

import os, sys
from inputs import *
import inputs
from stack4 import extract
import stitch


def run():
    work = Path("run")
    work.mkdir(exist_ok=True)
    for s in list(sites):
        if s.startswith("R"):
            sites[s][0][1] = 3648
    todo = [name(i, j) for i in (4, 3, 2, 5, 1, 6, 0, 7) for j in (1, 0)]
    kk = list(dict.fromkeys(k for s in todo for k in keys(s)))
    records = {}
    with ThreadPoolExecutor(18) as pool:
        tasks = {k: pool.submit(get, k) for k in kk}
        for s in todo:
            for k in keys(s):
                records[k] = tasks[k].result()
            (work / "inputs.json").write_text(json.dumps(records))
            dst = work / (s + ".npz")
            if not dst.exists():
                x = extract(sample(s, 6), 2, 4.5, 0.025)
                assert np.nanmax(abs(x * 2 - np.round(x * 2)), initial=0) < 0.00001
                np.savez_compressed(dst, x=np.nan_to_num(x * 2, nan=-1).astype("i2"))
                del x
            print(
                s,
                len(records),
                sum(v[0] for v in records.values()),
                int((stitch.read(s) >= 0).sum()),
                flush=True,
            )
    stitch.main(sorted(todo))


if __name__ == "__main__":
    run()
