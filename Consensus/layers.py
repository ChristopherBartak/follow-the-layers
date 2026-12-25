"""Reference-free V7 front end for a 128³ cube of CT and local surface estimates."""

from pathlib import Path
import sys, argparse, json, uuid

src = Path(__file__).resolve().parents[1]
for name in ["Guard", "Stack", "Roll", "Competitor"]:
    sys.path.insert(0, str(src / name))
import numpy as np
from scipy.ndimage import map_coordinates
from caution import caution
from fusion import context, infer, exportmask, guided_estimate
from local_io import click_indices
from stack4 import extract
from local_io import encode
import tifffile as tif


def forest(rect, order):
    if rect.shape != (154, 154, 154) or rect.dtype != np.uint8:
        raise ValueError("Use uint8 154³ thresholded recto with 13-voxel halo")
    a = rect.transpose(tuple(2 - order))[3::4, 3::4, :]
    x = extract(np.ascontiguousarray(a))[:, 3:35, 3:35] - 13
    x[(x < 0) | (x >= 128)] = np.nan
    return x


def load_crop(file):
    if file.is_dir():
        import zarr

        a = zarr.open_array(str(file), mode="r")
        if a.shape not in [(154,) * 3, (128,) * 3]:
            raise ValueError("Pass a local crop")
        return np.asarray(a)
    return np.load(file, allow_pickle=False)


def make_picker(folder, s, vol, paired, branch):
    order = s["order"]
    data = dict(
        order=order.tolist(),
        origin=s["world_xyz"].tolist(),
        key="07",
        site="local",
        volume=encode(vol.transpose(tuple(2 - order))[2::4].transpose(0, 2, 1)),
        ftl=encode(s["ftl"].astype("<f4")),
        sf=encode((s["sf"] if paired else s["sf"][:0]).astype("<f4")),
    )
    html = (src / "Consensus/pick.html").read_text()
    lines = []
    for line in html.splitlines():
        if "python Source/Competitor/manual.py" in line:
            line = (
                line.split('="python')[0]
                + '="python \\"$SRC/Consensus/layers.py\\" trace RUN "+file+" NEW_OUTPUT";'
            )
        lines.append(line)
    html = (
        "\n".join(lines)
        .replace("Layers / 06", "Layers / 07")
        .replace("__DATA__", json.dumps(data))
        .replace(
            "Save the JSON in your project root and run the command there.",
            "Save the JSON in your working directory. Replace RUN with the input folder and NEW_OUTPUT with an unused output folder.",
        )
    )
    html = html.replace("PHerc.139 · ", "CT · ")
    if not paired:
        name = "ScrollFiesta" if branch == "sf" else "FTL"
        html = html.replace('<span class="s">● ScrollFiesta</span>', "").replace(
            "● FTL", "● " + name
        )
        html = (
            html.replace(
                "<option>Both</option><option>ScrollFiesta</option><option>FTL</option>",
                "<option>" + name + "</option>",
            )
            .replace('if(m===0||m===1)dots(s,"#70eedf",-3);', "")
            .replace(
                'if(m===0||m===2)dots(f,"#ffac79",3);', 'if(m===0)dots(f,"#ffac79",0);'
            )
            .replace("from the two meshers", "from " + name)
        )
    (folder / "Pick.html").write_text(html)


def setup(a):
    s = {}
    obj = getattr(a, "sf_obj", None)
    branch = getattr(a, "source", "both") if a.pair else ("sf" if obj else "ftl")
    if not a.pair and getattr(a, "source", "both") != "both":
        raise ValueError("--source is for --pair archives")
    if a.pair:
        with np.load(a.pair) as q:
            s = {k: q[k] for k in ["world_xyz", "order", "sf", "ftl"]}
        with np.load(a.ct) as q:
            if not np.array_equal(s["world_xyz"], q["world_xyz"]) or not np.array_equal(
                s["order"], q["order"]
            ):
                raise ValueError("CT origin mismatch")
            vol = q["volume"]
        if branch != "both":
            s["sf"] = s["ftl"] = s[branch]
    else:
        if a.origin is None:
            raise ValueError("Missing working-level XYZ origin")
        s["world_xyz"] = np.array(a.origin)
        axis = int(a.axis == "y")
        s["order"] = np.array([2, 1 - axis, axis])
        if np.min(s["world_xyz"]) < 0:
            raise ValueError("Negative origin")
        if a.demo:
            from local_io import cube
            from inputs import get, locate, manifest, ThreadPoolExecutor
            from itertools import product

            w = s["world_xyz"]
            raw = cube(w)
            keys = list(product(*(range(j // 128, (j + 127) // 128 + 1) for j in w)))
            vol = np.empty((128, 128, 128), "u1")

            def fill(q):
                key = manifest["ct"] + "/".join(map(str, q[::-1]))
                get(key)
                tile = np.fromfile(locate(key), "u1").reshape((128,) * 3)
                org = np.array(q) * 128
                lo = np.maximum(org, w)
                hi = np.minimum(org, w) + 128

                def sl(j):
                    return tuple(map(slice, (lo - j)[::-1], (hi - j)[::-1]))

                vol[sl(w)] = tile[sl(org)]

            with ThreadPoolExecutor(3) as ex:
                list(ex.map(fill, keys))
        elif obj:
            from sf_input import raster

            vol = load_crop(a.ct)
            s["sf"], info = raster(obj, s["world_xyz"], s["order"])
            s["ftl"] = s["sf"]
            print(info)
        else:
            raw = load_crop(a.recto)
            vol = load_crop(a.ct)
        if not obj:
            s["ftl"] = forest(raw, s["order"])
            s["sf"] = s["ftl"]
    if vol.shape != (128,) * 3 or vol.dtype != np.uint8:
        raise ValueError("Use aligned ZYX uint8 CT, 128³")
    if list(s["order"]) not in [[2, 0, 1], [2, 1, 0]]:
        raise ValueError("Unsupported projection order")
    if (
        s["world_xyz"].shape != (3,)
        or not np.issubdtype(s["world_xyz"].dtype, np.integer)
        or np.min(s["world_xyz"]) < 0
    ):
        raise ValueError("Invalid XYZ origin")
    for key in ["ftl", "sf"]:
        x = s[key]
        if (
            x.ndim != 3
            or x.shape[1:] != (32, 32)
            or x.dtype.kind != "f"
            or np.any(np.isinf(x))
        ):
            raise ValueError("Invalid candidate grid")
    if not len(s["ftl"]):
        raise ValueError("No forest candidates")
    if a.scale < 1:
        raise ValueError("Scale must be a positive integer")
    a.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        a.out / "input.npz",
        **s,
        volume=vol,
        scale=a.scale,
        paired=branch == "both",
        source=branch,
    )
    make_picker(a.out, s, vol, branch == "both", branch)


def write_depth(folder, z, origin, order, scale, name):
    valid = np.isfinite(z)
    if not valid.any():
        return None
    path = folder / (name + ".tifxyz")
    path.mkdir()
    i, j = np.indices(z.shape)
    xyz = (
        np.stack([4 * i + 2, 4 * j + 2, z], -1)[..., np.argsort(order)] + origin
    ) * scale
    for k, c in enumerate("xyz"):
        tif.imwrite(
            path / (c + ".tif"),
            np.where(valid, xyz[:, :, k], -1).astype("<f4"),
            compression="deflate",
        )
    meta = dict(
        uuid=str(uuid.uuid4()),
        format="tifxyz",
        type="seg",
        scale=[1 / (4 * scale)] * 2,
        bbox=[xyz[valid].min(0).tolist(), xyz[valid].max(0).tolist()],
    )
    (path / "meta.json").write_text(json.dumps(meta, indent=1))
    restored = np.stack([tif.imread(path / (k + ".tif")) for k in "xyz"], -1)
    assert np.array_equal((restored >= 0).all(2), valid)
    assert np.allclose(restored[valid], xyz[valid], rtol=0, atol=0.005)
    return restored[..., order[2]].astype(float) / scale - origin[order[2]]


def texture(z, vol):
    rr, cc = np.indices((128, 128), dtype="f")
    pos = (np.stack((rr, cc)) - 2) / 4
    dep = map_coordinates(z, pos, order=1, cval=np.nan)
    # Disallow interpolation over a missing corner, including exact lattice samples.
    valid = (dep >= 6) & (dep <= 121)
    stack = np.zeros((13, 128, 128), "u1")
    for k in range(13):
        stack[k, valid] = map_coordinates(
            vol, [rr[valid], cc[valid], dep[valid] + k - 6], order=1
        )
    return stack, valid


def trace(a):
    with np.load(a.folder / "input.npz") as f:
        q = dict(f)
    world = json.loads(a.guides.read_text())
    clicks = click_indices(q, world)
    vol = q["volume"].transpose(tuple(2 - q["order"]))
    ct = context(vol)
    d = infer(q, clicks, ct)
    if not np.any(np.isfinite(d["trace"])):
        raise ValueError("No supported trace. Inspect the guide and depth axis.")
    a.out.mkdir(exist_ok=False, parents=True)
    meta = dict(
        source=str(q.get("source", "unknown")),
        sparse_guide_check=caution(q, clicks),
        guide_xyz_level=world,
        paired=bool(q["paired"]),
        origin_xyz=q["world_xyz"].tolist(),
        order=q["order"].tolist(),
        scale=int(q["scale"]),
        covered={},
    )
    for k in ("v6", "trace", "repair"):
        z = exportmask(d[k])
        meta["covered"][k] = int(np.isfinite(z).sum())
        write_depth(a.out, z, q["world_xyz"], q["order"], int(q["scale"]), k)
        stack, valid = texture(z, vol)
        tif.imwrite(
            a.out / (k + "_depth.tif"),
            stack,
            photometric="minisblack",
            compression="deflate",
        )
        tif.imwrite(a.out / (k + "_valid.tif"), valid.astype("u1") * 255)
    # Mark why every grid position needs inspection, even when a proposed trace is present.
    flags = np.zeros((32, 32), "u1")
    flags[~np.isfinite(exportmask(d["trace"]))] |= 1
    flags[abs(d["trace"] - d["v6"]) > 5] |= 2
    flags[abs(d["sffield"] - d["ftlfield"]) >= 3] |= 4
    flags[abs(d["repair"] - d["v6"]) > 0] |= 8
    flags[np.isfinite(d["trace"]) & ~np.isfinite(d["v6"])] |= 16
    tif.imwrite(a.out / "flags.tif", flags)
    np.savez_compressed(a.out / "review.npz", **d, flags=flags)
    (a.out / "record.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    m = p.add_subparsers(dest="mode", required=True)
    c = m.add_parser("prepare")
    g = c.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true")
    g.add_argument("--recto", type=Path)
    g.add_argument("--pair", type=Path)
    g.add_argument("--sf-obj", type=Path)
    c.add_argument("--source", choices=["both", "sf", "ftl"], default="both")
    c.add_argument("--ct", type=Path)
    c.add_argument("--origin", nargs=3, type=int)
    c.add_argument("--scale", type=int, default=4)
    c.add_argument("--axis", choices=["x", "y"], default="y")
    c.add_argument("out", type=Path)
    t = m.add_parser("trace")
    t.add_argument("folder", type=Path)
    t.add_argument("guides", type=Path)
    t.add_argument("out", type=Path)
    a = p.parse_args()
    if a.mode == "prepare":
        if not a.demo and a.ct is None:
            p.error("--ct is required for local inputs")
        if a.demo:
            a.origin = [3296, 2048, 6848]
            a.axis = "y"
            a.scale = 4
        setup(a)
    else:
        trace(a)
