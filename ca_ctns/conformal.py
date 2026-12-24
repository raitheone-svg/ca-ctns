"""Conformalized time-to-failure prediction intervals under right censoring.

A simplified *weighted split-conformal* lower bound. On a held-out calibration
split we form conformity scores on the UNCENSORED points (where the event time is
known), reweight them by inverse censoring probability (IPCW) to correct for the
censoring bias, take the weighted quantile, and subtract it from the predicted
median time to get a lower prediction bound L_i on the failure time.

Reported: empirical coverage P(T >= L) on test events and mean interval slack.
This is a transparent, defensible construction; it is not a full CQR and the
coverage guarantee is approximate under the IPCW reweighting (stated as such in
the manuscript's limitations).
"""
from __future__ import annotations
import numpy as np
from .metrics import _km_censoring


def predicted_median_time(S, t, level=0.5):
    """First grid time where S drops to `level`; else the last horizon."""
    N, L = S.shape
    out = np.full(N, t[-1])
    for i in range(N):
        below = np.where(S[i] <= level)[0]
        out[i] = t[below[0]] if len(below) else t[-1]
    return out


def _weighted_quantile(vals, weights, q):
    order = np.argsort(vals)
    v, w = vals[order], weights[order]
    cw = np.cumsum(w)
    if cw[-1] <= 0:
        return float(np.quantile(vals, q))
    cw = cw / cw[-1]
    return float(v[np.searchsorted(cw, q)])


def conformal_lower_bound(S_cal, cal, S_test, test, t, alpha=0.1):
    """Return dict with lower bounds on test and empirical coverage on test events."""
    med_cal = predicted_median_time(S_cal, t)
    med_test = predicted_median_time(S_test, t)
    y_cal, d_cal = cal["y"], cal["delta"]

    unc = d_cal == 1
    if unc.sum() < 5:
        return {"coverage": float("nan"), "mean_slack": float("nan"), "target": 1 - alpha}

    G = _km_censoring(t, y_cal, d_cal)
    idx = np.clip(np.searchsorted(t, y_cal[unc]), 0, len(t) - 1)
    w = 1.0 / G[idx]
    scores = med_cal[unc] - y_cal[unc]           # positive => predicted later than true
    q = _weighted_quantile(scores, w, 1 - alpha)
    lower = med_test - q

    y_test, d_test = test["y"], test["delta"]
    ev = d_test == 1
    if ev.sum() == 0:
        cov = float("nan")
    else:
        cov = float(np.mean(y_test[ev] >= lower[ev]))
    slack = float(np.mean(np.clip(y_test - lower, 0, None)))
    return {"coverage": cov, "mean_slack": slack, "target": 1 - alpha,
            "quantile_offset": q}
