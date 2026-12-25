"""Exploratory sparse-guide check. Flag for human review, never suppress the primary benchmark."""

import numpy as np
from fusion import prepare


def caution(s, clicks):
    if len(clicks) < 4:
        return dict(reason="few guides", tested=0, max_error=None, median_error=None)
    y, x, h = np.asarray(clicks).T
    xy = np.stack([y, x], 1)
    if np.linalg.matrix_rank(xy - xy.mean(0)) < 2:
        return dict(reason="collinear", tested=0, max_error=None, median_error=None)
    residuals = []
    for i, (r, c, z) in enumerate(clicks):
        others = list(clicks)
        others.pop(i)
        pred = prepare(s, others)["prior"]
        residuals.append(float(abs(pred[int(r), int(c)] - z)))
    m = float(np.median(residuals))
    worst = max(residuals)
    return dict(
        reason="inconsistent" if m > 8 or worst > 16 else "unflagged",
        tested=len(clicks),
        max_error=worst,
        median_error=m,
    )
