"""Read cropped PHerc.139 blocks in a common transverse, vertical and depth frame."""

from pathlib import Path
import numpy as np, json, urllib.request as ur, hashlib, time, itertools, os
from numcodecs import blosc
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

here = Path(__file__).resolve().parent
cache = Path(os.environ.get("STACK_CACHE", "cache"))
raw = Path(os.environ.get("STACK_EXTRA", "cache"))
manifest = json.load((here.parent / "Relay/sources.json").open())
host = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
# origin in X,Y,Z, dimensions in Z,U,D with D normal to the local family of sheets
sites = {
    "A": ([2304, 1920, 5376], [960, 1152, 576], 1),
    "B": ([1728, 2688, 5568], [768, 960, 768], 0),
    "C": ([4032, 2304, 4992], [768, 960, 960], 0),
    "D": ([1728, 2880, 3648], [960, 960, 960], 0),
    "E": ([2880, 3648, 3264], [768, 960, 768], 1),
}
sites.update(
    F=([3840, 3072, 2304], [768, 960, 960], 0),
    G=([2880, 1728, 6528], [768, 960, 768], 1),
)


def axes(site):
    origin, shape, d = sites[site]
    return np.array(origin), np.array(shape), np.array([2, 1 - d, d])


def path(name):
    return cache / name if (cache / name).is_file() else raw / name


def download(key):
    p = path(key)
    if p.is_file():
        return
    for j in range(4):
        try:
            with ur.urlopen(host + key, timeout=50) as f:
                b = f.read(16000000)
            if key.startswith(manifest["recto"]):
                assert len(blosc.decompress(b)) == 192**3
            if key.startswith(manifest["ct"]):
                assert len(b) == 128**3
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b)
            return
        except Exception as e:
            if j == 3:
                raise
            time.sleep(j + 1)


def fetch(keys):
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(download, sorted(set(keys))))


def keys(site):
    org, shape, order = axes(site)
    return [
        manifest["recto"] + "/".join(map(str, k[::-1]))
        for k in itertools.product(
            *(
                range(i // 192, (i + s) // 192)
                for i, s in zip(org, shape[order.argsort()])
            )
        )
    ]


def sample(site, stride=4):
    org, shape, order = axes(site)
    assert 192 % stride == 0
    out = np.empty(shape // [stride, stride, 1], "u1")
    for k in keys(site):
        loc = (np.array(k.split("/")[-3:], int)[::-1] * 192 - org)[order] // [
            stride,
            stride,
            1,
        ]
        tile = (
            np.frombuffer(blosc.decompress(path(k).read_bytes()), "u1")
            .reshape((192,) * 3)
            .transpose(tuple(2 - order))[::stride, ::stride]
        )
        out[tuple(map(slice, loc, loc + tile.shape))] = tile
    return out


if __name__ == "__main__":
    import sys

    for s in sys.argv[1:]:
        kk = keys(s)
        print(s, len(kk), sum(not path(k).is_file() for k in kk), flush=True)
        fetch(kk)
        print(s, "fetched", flush=True)
