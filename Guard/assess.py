from guard import *
from pathlib import Path
from repair import anchors
from stitch import crop
import csv


def fields():
    for group, base, ss in [
        ("dev", "run", list("ABCDEFG")),
        ("north", "run", [f"R{i}{j}" for i, j in np.ndindex(4, 2)]),
        ("south", "run/other/run", [f"R{i}{j}" for i, j in np.ndindex(7, 2)]),
    ]:
        for s in ss:
            a = np.load(Path(base) / (s + "guided.npz"))
            yield group, s, a["x"], a["ref"]


def collect():
    rows = []
    for group, s, obs, truth in fields():
        for w, (t, (_, old, new, f)) in enumerate(zip(truth, obs)):
            mask = np.zeros(t.shape, bool)
            if len(s) == 1:
                mask[:] = True
            else:
                mask[crop(s)] = True
            mask[tuple(anchors(t.shape).T)] = False
            lab, r = blocks(old, new, f)
            if r is None:
                continue
            eo, ep = abs(t - old), abs(t - new)
            hist = lambda m: np.bincount(lab[m & mask], minlength=len(r) + 1)[1:]
            values = [
                hist((eo > 8) & (ep <= 5)),
                hist((ep > 8) & (eo <= 5)),
                hist(eo > 8) - hist(ep > 8),
                hist(ep <= 5) - hist(eo <= 5),
                hist(np.isfinite(t)),
            ]
            for j, record in enumerate(np.column_stack((r, *values))):
                rows.append([group, s, w + 39, j + 1, *record])
    with open("blocks.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            "group s w id size border old new jumpold jumpnew fieldold fieldnew delta fixed broke net hit valid".split()
        )
        writer.writerows(rows)


if __name__ == "__main__":
    collect()
