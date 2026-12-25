"""Select a depth proposal without reading mesh targets, scan IDs or scores."""

import numpy as np
from scipy import ndimage as nd
from fusion import infer, samples
from terrain import graph, adjust, search


def alternatives(s, g, ct, d=None):
    if not g:
        raise ValueError("At least one measured guide is needed")
    if d is None:
        d = infer(s, g, ct)
    p = d["prior"]
    v = d["v6"]
    j = d["trace"]
    f = p + 0.45 * (d["dense"] - p)
    contact = np.where((f >= 0) & (f < 127) & (samples(ct, f) >= 50), f, j)
    # Project on a shorter range of local component slopes. Recheck CT after adjustment.
    q = adjust(graph(s), p, g, radii=(5, 3, 2, 2), reg=0.15, grad=0.05, lock=0.01)
    slope = search(d, q, ct)
    r, c, h = np.asarray(g, dtype=float).T
    plane = np.c_[r, c, np.ones(len(h))]
    error = h - plane @ np.linalg.lstsq(plane, h, rcond=None)[0]
    rms = float(np.sqrt(np.mean(error**2)))
    tilt = float(np.mean(np.hypot(*np.gradient(p))))
    spread = float(np.percentile(abs(q - p), 90))
    low = len(h) < 4 and spread > 4
    conflict = (rms > 6 and spread > 4) or rms > 12
    angled = rms > 6 or tilt > 4.5
    control = v if low or conflict else j
    if low:
        route = "sparse"
        proposal = v
    elif conflict:
        route = "conflict"
        # Keep existing depths. Only extend holes near neighborhoods of close agreement.
        ok = np.isfinite(v) & np.isfinite(slope) & (abs(v - slope) < 4)
        support = nd.gaussian_filter(ok.astype("f"), 2)
        proposal = np.where(np.isfinite(v), v, np.where(support > 0.37, slope, np.nan))
    elif angled:
        route = "steep"
        proposal = slope
    else:
        route = "regular"
        proposal = contact
    meta = dict(
        route=route, plane_rms=rms, mean_tilt=tilt, p90_change=spread, guides=len(g)
    )
    return dict(v8=proposal, contact=contact, slope=slope, fallback=control), meta


def new_model(s, g, ct, d=None):
    return alternatives(s, g, ct, d)[0]
