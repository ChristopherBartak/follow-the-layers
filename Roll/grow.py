from inputs import *
from stack4 import extract


def run():
    left = [name(i, j) for i in range(8) for j in range(2)]
    while left:
        for s in left.copy():
            if not Path("run/" + s + ".ready").is_file():
                continue
            left.remove(s)
            p = Path("run/" + s + ".npz")
            if p.exists():
                continue
            t = time.time()
            a = sample(s, 6)
            x = extract(a, 2, 4.5, 0.025)
            assert np.nanmax(abs(x * 2 - np.round(x * 2)), initial=0) < 0.00001
            print(
                s,
                len(x),
                np.isfinite(x).sum(),
                np.isfinite(x[:6]).mean((1, 2)).round(3),
                time.time() - t,
                flush=True,
            )
            np.savez_compressed(p, x=np.nan_to_num(x * 2, nan=-1).astype("i2"))
            del x, a
        if left:
            time.sleep(2)


if __name__ == "__main__":
    run()
