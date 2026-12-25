"""Resumable review of an input crop. Never write to a source mesh or to a database."""

from pathlib import Path
import numpy as np
from guard import protected, blocks
from repair import correction, anchors
import json, base64, hashlib, html, argparse, sys
from stack4 import extract
from inputs import sites
import tifffile

here = Path(__file__).resolve().parent


def tint(x):
    return base64.b64encode(np.ascontiguousarray(x).tobytes()).decode()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root, points, depth, axis, pitch, scale, name):
    p = root / (name + ".tifxyz")
    p.mkdir()
    # Reject edges with >8 voxel jumps, including those created by manual choices.
    safe = np.isfinite(depth)
    for k in [0, 1]:
        jumps = abs(np.diff(depth, axis=k)) > 8
        for i in [0, 1]:
            sl = [slice(None)] * 2
            sl[k] = slice(i, i + jumps.shape[k])
            safe[tuple(sl)] &= ~jumps
    if not safe.any():
        raise ValueError("No safe positions to export")
    xyz = np.stack([*np.indices(depth.shape) * pitch, depth], axis=-1)[
        ..., np.argsort([2, 1 - axis, axis])
    ]
    xyz = (xyz + points) * scale
    for k, c in enumerate("xyz"):
        tifffile.imwrite(
            p / (c + ".tif"),
            np.where(safe, xyz[..., k], -1).astype("f"),
            compression="deflate",
        )
    meta = dict(
        type="seg",
        format="tifxyz",
        uuid=p.stem,
        scale=[1 / (pitch * scale)] * 2,
        bbox=[xyz[safe].min(0).tolist(), xyz[safe].max(0).tolist()],
    )
    (p / "meta.json").write_text(json.dumps(meta, indent=2))
    return int(safe.sum())


def package(out, xs, clicks, org, axis, pitch, scale, site, ct=None):
    raw, old, wide, field = correction(xs, site, clicks)
    if not np.any(np.isfinite(old)):
        raise ValueError("Guides did not reach any ridge")
    trial = np.where(np.isfinite(old), wide, np.nan)
    labels, metrics = blocks(old, trial, field)
    after = protected(old, trial, field)
    active = []
    zones = []
    if metrics is not None:
        for idx, (size, border, c0, c1, j0, j1, *_) in enumerate(metrics, 1):
            y, x = np.where(labels == idx)
            auto = bool(c1 < c0 and j1 < j0)
            if auto:
                active.append(idx)
            zones.append(
                dict(
                    id=idx,
                    n=int(size),
                    j=[int(j0), int(j1)],
                    cost=[round(float(c0), 1), round(float(c1), 1)],
                    auto=auto,
                    r=int(np.median(y)),
                    c=int(np.median(x)),
                )
            )
    out.mkdir(parents=True, exist_ok=False)
    origin = np.array(org, int)
    np.savez_compressed(
        out / "edits.npz",
        before=old,
        proposal=trial,
        labels=labels,
        origin=origin,
        axis=axis,
        pitch=pitch,
        scale=scale,
        guide=np.array(clicks),
    )
    token = checksum(out / "edits.npz")
    for name, v in [("original", old), ("guarded", after)]:
        export(out, origin, v, axis, pitch, scale, name + "_" + token[:10])
    obj = dict(
        shape=list(old.shape),
        before=tint(old.astype("<f4")),
        proposal=tint(trial.astype("<f4")),
        labels=tint(labels.astype("<i4")),
        zones=zones,
        token=token,
        origin=org,
        axis=int(axis),
        pitch=pitch,
        scale=scale,
    )
    if ct is not None:
        # Transverse CT traces displayed at the exact visible mesh grid rows.
        view = ct.transpose(0, 1 + axis, 2 - axis)[::pitch, ::pitch, :]
        if view.shape[:2] != old.shape:
            raise ValueError("CT frame mismatch")
        obj.update(ct=tint(view), D=view.shape[2])
    (out / "Review.html").write_text(
        (here / "editor.html")
        .read_text()
        .replace("/*DATA*/", json.dumps(obj, separators=(",", ":")))
    )
    (out / "automatic.json").write_text(json.dumps(dict(token=token, accept=active)))
    print(
        "Edits",
        len(zones),
        "accepted",
        len(active),
        "covered",
        int(np.isfinite(old).sum()),
    )


def commit(review, choice, out):
    path = review / "edits.npz"
    data = json.loads(choice.read_text())
    if data["token"] != checksum(path):
        raise ValueError("The decision belongs to a different input")
    with np.load(path, allow_pickle=False) as q:
        lab = q["labels"]
        if not isinstance(data["accept"], list) or any(
            type(i) != int or i < 1 or i > int(lab.max()) for i in data["accept"]
        ):
            raise ValueError("Invalid edit number")
        z = np.where(np.isin(lab, data["accept"]), q["proposal"], q["before"])
        out.mkdir(exist_ok=False, parents=True)
        export(
            out,
            q["origin"],
            z,
            int(q["axis"]),
            int(q["pitch"]),
            int(q["scale"]),
            "reviewed_" + checksum(choice)[:12],
        )
        (out / "decision.json").write_text(json.dumps(data))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--demo", choices=[39, 44], type=int)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--recto", type=Path)
    p.add_argument("--ct", type=Path)
    p.add_argument("--guides", type=Path)
    p.add_argument("--origin", nargs=3, type=int, default=[0, 0, 0])
    p.add_argument("--pitch", type=int, default=6)
    p.add_argument("--scale", type=int, default=4)
    p.add_argument("--axis", choices=["x", "y"], default="y")
    p.add_argument("--review", type=Path)
    p.add_argument("--decisions", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if a.review:
        return commit(a.review, a.decisions, a.out)
    if a.demo:
        from inputs import keys, get, manifest, sample, axes, ThreadPoolExecutor
        from truth import readsite

        s = "R31"
        if a.fetch:
            with ThreadPoolExecutor(6) as pool:
                list(
                    pool.map(
                        get,
                        keys(s)
                        + [manifest["xyz"][str(a.demo)] + k + ".tif" for k in "xyz"],
                    )
                )
        t = readsite(s, a.demo, 6)
        clicks = [
            (int(i), int(j), float(t[i, j]))
            for i, j in anchors(t.shape)
            if np.isfinite(t[i, j])
        ]
        return package(
            a.out, extract(sample(s, 6)), clicks, axes(s)[0].tolist(), 1, 6, 4, s
        )
    if not a.recto or not a.guides:
        p.error("Provide --recto and --guides or use --demo")

    def read(f):
        if f.is_dir():
            import zarr

            return np.asarray(zarr.open_array(str(f), mode="r"))
        return np.load(f, mmap_mode="r", allow_pickle=False)

    arr = read(a.recto)
    ct = read(a.ct) if a.ct else None
    if (
        arr.ndim != 3
        or arr.dtype != np.uint8
        or (ct is not None and (ct.shape != arr.shape or ct.dtype != np.uint8))
    ):
        raise ValueError("Use aligned uint8 ZYX volumes")
    axis = int(a.axis == "y")
    pitch = a.pitch
    if min(pitch, a.scale) < 1 or min(a.origin) < 0:
        raise ValueError("Invalid frame values")
    ordered = arr.transpose(0, 1 + axis, 2 - axis)
    s = "local"
    sites[s] = (a.origin, list(ordered.shape), axis)
    sub = ordered[::pitch, ::pitch, :]
    clicks = []
    for point in json.loads(a.guides.read_text()):
        u = (np.asarray(point, dtype=float) / a.scale - a.origin)[[2, 1 - axis, axis]]
        i, j = np.rint(u[:2] / pitch).astype(int)
        if not (
            0 <= i < sub.shape[0] and 0 <= j < sub.shape[1] and 0 <= u[2] < sub.shape[2]
        ):
            raise ValueError("Out-of-bounds guide")
        clicks.append((int(i), int(j), u[2]))
    if len(set(t[:2] for t in clicks)) != len(clicks):
        raise ValueError("Overlapping guide points")
    return package(a.out, extract(sub), clicks, a.origin, axis, pitch, a.scale, s, ct)


if __name__ == "__main__":
    main()
