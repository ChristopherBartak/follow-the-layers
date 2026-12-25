import store4 as io
from store4 import Path, host, manifest, keys, sites, sample, axes
from concurrent.futures import ThreadPoolExecutor
import json, os, time, hashlib, urllib.request as ur
from numcodecs import blosc
import numpy as np

here5 = Path(__file__).resolve().parent
dst = Path(os.environ.get("ROLL_CACHE", "run/cache"))
io.path_orig = io.path


def locate(k):
    p = io.path_orig(k)
    return p if p.is_file() else dst / k


io.path = locate


def name(a, b):
    return "R%d%d" % (a, b)


for a in range(8):
    for b in range(2):
        sites[name(a, b)] = (
            [2112 + b * 768, 1536, 2112 + a * 768],
            [960, 960, 1344],
            1,
        )


def get(k):
    p = locate(k)
    if not p.is_file():
        for j in range(4):
            try:
                with ur.urlopen(host + k, timeout=45) as f:
                    b = f.read(128 * 1024**2 + 1)
                    if len(b) > 128 * 1024**2:
                        raise ValueError("Input exceeds 128 MiB per file. Check the archive version.")
                if k.startswith(manifest["recto"]):
                    assert len(blosc.decompress(b)) == 192**3
                elif k.startswith(manifest["ct"]):
                    assert len(b) == 128**3
                else:
                    assert len(b) > 0
                p.parent.mkdir(exist_ok=True, parents=True)
                tmp = p.with_suffix(".part" + str(os.getpid()))
                tmp.write_bytes(b)
                tmp.replace(p)
                break
            except Exception as e:
                if getattr(e, "code", 0) == 404 and k.startswith(manifest["recto"]):
                    b = blosc.compress(
                        np.zeros(192**3, "u1"),
                        typesize=1,
                        clevel=1,
                        cname=b"zstd",
                        shuffle=1,
                    )
                    p.parent.mkdir(exist_ok=True, parents=True)
                    p.with_suffix(".zero").touch()
                    p.write_bytes(b)
                    break
                if j == 3:
                    raise
                time.sleep(j + 1)
    if p.with_suffix(".zero").exists():
        return [0, "zarr_fill_0"]
    if p.exists():
        return [p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()]


def inventory():
    Path("run").mkdir(exist_ok=True, parents=True)
    data = {}
    for a in (4, 3, 2, 1, 0, 6, 7, 5):
        for b in (0, 1):
            s = name(a, b)
            kk = sorted(set(keys(s)) - set(data))
            print(s, len(kk), sum(not locate(k).is_file() for k in kk), flush=True)
            with ThreadPoolExecutor(10) as ex:
                for k, r in zip(kk, ex.map(get, kk)):
                    if r:
                        data[k] = r
            Path("run/" + s + ".ready").touch()
            print("done", s, len(data), sum(v[0] for v in data.values()), flush=True)
            Path("run/inputs.json").write_text(json.dumps(data))


if __name__ == "__main__":
    inventory()
