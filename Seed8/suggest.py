"""Propose one more transverse location for a user to inspect. No reference access."""

from pathlib import Path
import sys
import numpy as np

source = Path(__file__).resolve().parents[1]
for sub in ["Stack", "Roll", "Guard", "Consensus", "Seed8"]:
    if (source / sub).exists() and str(source / sub) not in sys.path:
        sys.path.insert(0, str(source / sub))

from flow import predict as transport
from fusion import infer, context

GRID = tuple((r, c) for r in (8, 16, 24) for c in (8, 16, 24))
rr, cc = np.indices((32, 32), dtype="f")


def kernel(r, c):
    return np.exp(-((rr - r) ** 2 + (cc - c) ** 2) / (2 * 7.0**2))


def suggest(q, clicks, skip=(), *, field=None, ct=None, current=None):
    """Return (row,column) or None. Inputs are V7 working grid triples and optional blocked pairs."""
    g = [(int(r), int(c), float(d)) for r, c, d in clicks]
    if any(not (0 <= r < 32 and 0 <= c < 32 and 0 <= d < 128) for r, c, d in g):
        raise ValueError("Out-of-cube guide")
    occupied = {(r, c) for r, c, d in g} | {tuple(map(int, p)) for p in skip}
    slots = [p for p in GRID if p not in occupied]
    if not slots:
        return None
    if not g:
        return min(slots, key=lambda p: (p[0] - 16) ** 2 + (p[1] - 16) ** 2)
    if field is None or ct is None:
        raw = q["volume"].transpose(tuple(2 - q["order"]))
        if ct is None:
            ct = context(raw)
        if field is None:
            field = transport(raw, [g[0]])[0]
    if current is None:
        current = infer(q, g, ct)
    # Local disagreement is a reason to request a measured depth, never to invent one.
    # Penalize redundant requests, downweight center estimates outside the crop.
    prior = current["prior"]
    offset = np.minimum(1, abs(field - prior) / 7)
    disagreement = np.minimum(1, abs(current["sffield"] - current["ftlfield"]) / 4)
    no_contact = ~np.isfinite(current["trace"])
    risk = 0.25 + 0.75 * offset + 0.65 * disagreement + 1.7 * no_contact
    visibility = np.clip(np.minimum(prior + 5, 132 - prior) / 9, 0.02, 1)
    weight = risk * visibility
    seen = np.maximum.reduce([kernel(r, c) for r, c, d in g])

    def benefit(p):
        val = (np.maximum(0, kernel(*p) - seen) * weight).sum()
        return float(val * (0.1 + 0.9 * visibility[p]))

    return max(slots, key=benefit)
