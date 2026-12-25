"""Evaluation metrics implemented from scratch (NumPy).

Discrimination : Harrell's C, Uno's IPCW C, Antolini's time-dependent C.
Calibration    : IPCW integrated Brier score, D-calibration (Haider et al. 2020).
Synthetic only : survival-curve recovery error vs. the known ground truth.

All operate on a predicted survival matrix S[N,L] on a shared grid t[L].
"""
from __future__ import annotations
import numpy as np

try:
    from scipy.stats import chi2 as _chi2
    def _chi2_sf(x, df): return float(_chi2.sf(x, df))
except Exception:                                # Wilson-Hilferty fallback
    import math
    def _chi2_sf(x, df):
        z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        return 0.5 * math.erfc(z / math.sqrt(2))


def _km_censoring(t, y, delta):
    L = len(t); G = np.ones(L); cur = 1.0
    for k in range(L):
        at_risk = np.sum(y >= t[k])
        cens = np.sum((y == t[k]) & (delta == 0))
        if at_risk > 0 and cens > 0:
            cur *= (1 - cens / at_risk)
        G[k] = cur
    return np.clip(G, 0.05, 1.0)


def risk_score(S):
    """Scalar risk for ranking = probability of event by the last horizon."""
    return 1.0 - S[:, -1]


def harrell_c(risk, y, delta):
    n = len(y); num = den = 0.0
    for i in range(n):
        if delta[i] != 1:
            continue
        for j in range(n):
            if y[j] > y[i]:
                den += 1
                if risk[i] > risk[j]:
                    num += 1
                elif risk[i] == risk[j]:
                    num += 0.5
    return num / den if den > 0 else float("nan")


def uno_c(risk, y, delta, t):
    """IPCW (Uno) concordance: weight comparable pairs by 1/G(Y_i)^2."""
    G = _km_censoring(t, y, delta)
    def Gat(v):
        return G[np.clip(np.searchsorted(t, v), 0, len(t) - 1)]
    n = len(y); num = den = 0.0
    for i in range(n):
        if delta[i] != 1:
            continue
        w = 1.0 / (Gat(y[i]) ** 2)
        for j in range(n):
            if y[j] > y[i]:
                den += w
                if risk[i] > risk[j]:
                    num += w
                elif risk[i] == risk[j]:
                    num += 0.5 * w
    return num / den if den > 0 else float("nan")


def antolini_c(S, t, y, delta):
    """Time-dependent concordance using S_i(T_i) at the earlier event time."""
    idx = np.clip(np.searchsorted(t, y), 0, len(t) - 1)
    n = len(y); num = den = 0.0
    for i in range(n):
        if delta[i] != 1:
            continue
        Si_Ti = S[i, idx[i]]
        for j in range(n):
            if y[j] > y[i]:
                Sj_Ti = S[j, idx[i]]
                den += 1
                if Si_Ti < Sj_Ti:
                    num += 1
                elif Si_Ti == Sj_Ti:
                    num += 0.5
    return num / den if den > 0 else float("nan")


def integrated_brier(S, t, y, delta):
    """IPCW integrated Brier score (Graf et al. 1999)."""
    G = _km_censoring(t, y, delta)
    L = len(t)
    idx_y = np.clip(np.searchsorted(t, y), 0, L - 1)
    bs = np.zeros(L)
    for m in range(L):
        surv = (y > t[m]).astype(float)
        early = ((y <= t[m]) & (delta == 1)).astype(float)
        w_s = surv / G[m]
        w_e = early / G[idx_y]
        contrib = w_s * (1 - S[:, m]) ** 2 + w_e * (S[:, m]) ** 2
        bs[m] = contrib.mean()
    d = np.diff(t)
    return float((0.5 * (bs[1:] + bs[:-1]) * d).sum() / (t[-1] - t[0]))


def d_calibration(S, t, y, delta, n_bins=10):
    """Haider et al. (2020) D-calibration. Returns (statistic, p_value).
    p>0.05 => not rejected => the predicted distributions are calibrated."""
    idx_y = np.clip(np.searchsorted(t, y), 0, len(t) - 1)
    S_at_Y = S[np.arange(len(y)), idx_y]
    bins = np.zeros(n_bins)
    bw = 1.0 / n_bins
    for i in range(len(y)):
        s = float(np.clip(S_at_Y[i], 1e-6, 1 - 1e-6))
        if delta[i] == 1:                        # event: S(T) ~ Uniform(0,1)
            b = min(int(s / bw), n_bins - 1)
            bins[b] += 1.0
        else:                                    # censored: mass uniform on [0, s]
            b_c = min(int(s / bw), n_bins - 1)
            for b in range(n_bins):
                lo, hi = b * bw, (b + 1) * bw
                if hi <= s:
                    bins[b] += bw / s
                elif lo < s:
                    bins[b] += (s - lo) / s
    expected = len(y) / n_bins
    stat = float(((bins - expected) ** 2 / expected).sum())
    return stat, _chi2_sf(stat, n_bins - 1)


def survival_recovery_rmse(S_pred, S_true, t):
    """Synthetic only: time-integrated RMSE between predicted and true survival."""
    err = (S_pred - S_true) ** 2
    d = np.diff(t)
    ise = (0.5 * (err[:, 1:] + err[:, :-1]) * d).sum(axis=1) / (t[-1] - t[0])
    return float(np.sqrt(ise.mean()))


def stratified_concordance(S, t, y, delta, groups, min_events=5):
    """Within-group (e.g. per drive model) concordance, macro-averaged across groups.

    Pooled concordance over heterogeneous groups rewards separating low- from
    high-risk GROUPS as much as ranking within a group. This computes Harrell's,
    Uno's and Antolini's C inside each group with at least ``min_events`` events and
    reports the macro-mean, isolating genuine within-group time-to-failure ranking.
    """
    groups = np.asarray(groups)
    r = risk_score(S)
    per = {}
    for g in np.unique(groups):
        mask = groups == g
        if int(delta[mask].sum()) < min_events:
            continue
        per[str(g)] = {
            "n": int(mask.sum()), "events": int(delta[mask].sum()),
            "harrell_c": harrell_c(r[mask], y[mask], delta[mask]),
            "uno_c": uno_c(r[mask], y[mask], delta[mask], t),
            "antolini_c": antolini_c(S[mask], t, y[mask], delta[mask]),
        }
    out = {"per_model": per}
    if per:
        for key in ("harrell_c", "uno_c", "antolini_c"):
            vals = [v[key] for v in per.values() if not np.isnan(v[key])]
            out["macro_" + key] = float(np.mean(vals)) if vals else float("nan")
        out["n_groups"] = len(per)
    return out


def concordance_decomposition(S, t, y, delta, groups):
    """Exact split of pooled Harrell's C into within- and between-family parts:
    C_pooled = w_within * C_within,pair + w_between * C_between, where weights are the
    fractions of comparable pairs and C_within,pair is pair-weighted (not macro).
    Substantiates the pooling-inflation claim (finding i)."""
    groups = np.asarray(groups)
    r = risk_score(S)
    n = len(y)
    num_w = den_w = num_b = den_b = 0.0
    for i in range(n):
        if delta[i] != 1:
            continue
        gi, ri = groups[i], r[i]
        for j in range(n):
            if y[j] > y[i]:
                c = 1.0 if ri > r[j] else (0.5 if ri == r[j] else 0.0)
                if groups[j] == gi:
                    den_w += 1; num_w += c
                else:
                    den_b += 1; num_b += c
    den = den_w + den_b
    f = lambda a, b: (a / b) if b > 0 else float("nan")
    Cw, Cb, Cp = f(num_w, den_w), f(num_b, den_b), f(num_w + num_b, den)
    ww, wb = f(den_w, den), f(den_b, den)
    return {"pooled_harrell_c": Cp, "within_pair_harrell_c": Cw,
            "between_harrell_c": Cb, "w_within": ww, "w_between": wb,
            "identity_check": (ww * Cw + wb * Cb) if den > 0 else float("nan"),
            "n_within_pairs": int(den_w), "n_between_pairs": int(den_b)}


def evaluate(S, t, y, delta, S_true=None):
    r = risk_score(S)
    out = {
        "harrell_c": harrell_c(r, y, delta),
        "uno_c": uno_c(r, y, delta, t),
        "antolini_c": antolini_c(S, t, y, delta),
        "ibs": integrated_brier(S, t, y, delta),
    }
    stat, p = d_calibration(S, t, y, delta)
    out["dcal_stat"], out["dcal_p"] = stat, p
    if S_true is not None:
        out["surv_rmse"] = survival_recovery_rmse(S, S_true, t)
    return out
