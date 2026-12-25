"""Check automatic choices on the two R31 demos. Reference meshes are used for scoring."""
from pathlib import Path
import json
import numpy as np
from stitch import crop
from truth import readsite

def score(w):
    folder = Path(f"W{w}")
    t = readsite("R31", w, 6)
    keep = np.zeros(t.shape, bool)
    keep[crop("R31")] = True
    with np.load(folder / "edits.npz") as q:
        for i, j, _ in q["guide"]:
            keep[int(i), int(j)] = False
        accepted = json.loads((folder / "automatic.json").read_text())["accept"]
        selected = np.isin(q["labels"], accepted)
        a, b = q["before"], q["proposal"]
        for stage, y in [("offset", a), ("V5", b), ("V6", np.where(selected, b, a))]:
            e = abs(y[keep] - t[keep])
            print(w, stage, int(np.isfinite(e).sum()), int((e <= 5).sum()), int((e > 8).sum()))

if __name__ == "__main__":
    print("Winding stage covered within5 beyond8")
    for winding in [44, 39]:
        score(winding)
