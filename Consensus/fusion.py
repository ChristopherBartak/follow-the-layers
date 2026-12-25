"""Combine two transported guide fields. Only surface candidates, sparse guides and CT at inference."""

import numpy as np
from scipy import ndimage as nd
from repair import correction
from guard import protected
from store4 import sites


def prepare(sheets, clicks):
    shape = sheets["sf"].shape[1:]
    if len(clicks) == 0:
        return None
    key = "consensus_local"
    order = sheets["order"]
    sites[key] = (sheets["world_xyz"], [*shape, 128], int(order[2]))
    d = {}
    for tag in ["sf", "ftl"]:
        raw, off, wide, field = correction(sheets[tag], key, clicks)
        d[tag] = protected(off, wide, field)
        d[tag + "field"] = field
        d[tag + "wide"] = np.where(np.isfinite(raw), wide, np.nan)
        d[tag + "offset"] = off
    for key, tail in [("v6", ""), ("v5", "wide"), ("offset", "offset")]:
        first = d["sf" + tail]
        second = d["ftl" + tail]
        d[key] = np.where(np.isfinite(first), first, second)
    d["prior"] = (d["sffield"] + d["ftlfield"]) / 2
    return d


def samples(ct, q):
    y, x = np.indices(q.shape[-2:]) * 4 + 2
    return nd.map_coordinates(ct, np.broadcast_arrays(y, x, q), order=1, cval=0.0)


def context(vol):
    g = nd.gaussian_filter(vol.astype("f"), (0.9, 0.9, 0.65))
    return g


def likelihood(d, ct):
    p = d["prior"]
    off = np.linspace(-9, 9, 37, dtype="f")[:, None, None]
    grid = p + off
    value = samples(ct, grid)
    peaks = np.clip((value - 46) / 46, 0, 1)
    votes = np.zeros_like(peaks)
    for s in ["sf", "ftl"]:
        z = d[s]
        votes += 0.5 * np.nan_to_num(np.exp(-0.5 * ((z - grid) / 2.3) ** 2))
    return grid, off, value, peaks, votes


def project(d, ct, strength=1.0, sigma=1.25, reach=3.8, weight=0.7):
    grid, off, value, peaks, votes = likelihood(d, ct)

    def smooth(a):
        return nd.gaussian_filter(a, (0, sigma, sigma))

    evidence = peaks * strength + weight * votes
    score = 0.5 * evidence + 0.5 * smooth(evidence) - 0.5 * (off / reach) ** 2
    score[(grid < 0) | (grid >= 127)] = -99
    take = np.argmax(score, axis=0, keepdims=True)

    def pick(data):
        return np.take_along_axis(data, take, axis=0)[0]

    dep = pick(grid)
    contact = pick(value)
    return np.where((dep >= 0) & (dep < 127), dep, np.nan), contact


def exportmask(z):
    ok = (z >= 0) & (z < 128)
    for k in [-1, -2]:
        jump = abs(np.diff(z, axis=k)) > 8
        for j in range(2):
            s = [slice(None)] * z.ndim
            s[k] = slice(j, j + jump.shape[k])
            ok[tuple(s)] &= ~jump
    return np.where(ok, z, np.nan)


def guided_estimate(d, ct):
    """Primary supported trace. The dense option exposes weakly supported interpolations."""
    z, _ = project(d, ct, sigma=1.2, reach=3.6, weight=0.4)
    p = d["prior"]
    shift = z - p
    weight = nd.gaussian_filter(np.isfinite(shift).astype("f"), 0.85)
    filtered = (
        nd.gaussian_filter(np.nan_to_num(shift), 0.85) / np.maximum(0.001, weight) + p
    )
    dense = np.where((samples(ct, filtered) > 54) & np.isfinite(z), filtered, z)
    contact = samples(ct, dense)
    supported = (contact >= 50) & (dense >= 0) & (dense < 127)
    trace = np.where(supported, dense, np.nan)
    return dense, trace


def infer(sheets, clicks, ct, controls=False):
    d = prepare(sheets, clicks)
    if d is None:
        return None
    prior = d["prior"]
    old = d["v6"]
    dense, trace = guided_estimate(d, ct)
    change = (
        (abs(d["sffield"] - d["ftlfield"]) < 3)
        & (abs(trace - prior) < 4)
        & (abs(old - prior) - abs(trace - prior) > 2)
        & (abs(trace - old) > 3)
    )
    repair = np.where(change, trace, old)
    d.update(dense=dense, trace=trace, repair=repair)
    if controls:
        for tag in ["sf", "ftl"]:
            separate = d.copy()
            separate["prior"] = d[tag + "field"]
            separate["ftl"] = separate["sf"] = d[tag]
            d[tag + "only"] = guided_estimate(separate, ct)[1]
    return d
