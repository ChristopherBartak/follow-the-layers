"""Test guided repair on the second volume, separately. Run from other/."""

from trial import *
import trial


def run():
    cases = [name(i, j) for i, j in np.ndindex(8, 2)]
    for s in cases:
        sites[s][0][1] = 3648
    out.mkdir(exist_ok=True, parents=True)
    for s in cases:
        scores(s)
    summary(cases)


if __name__ == "__main__":
    run()
