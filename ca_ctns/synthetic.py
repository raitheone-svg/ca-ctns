"""Reproducible synthetic survival benchmark built on irregularly-sampled,
time-dependent telemetry with KNOWN time-dependent hazard functions.

Three hazard scenarios (as in the experimental design):
  S1  nonlinear proportional hazards           -> lambda(t) = l0 * exp(phi(x))     (PH)
  S2  time-varying covariate effects           -> lambda(t) = l0 * exp(beta(t).x(t))
  S3  non-proportional, time-dependent hazard  -> lambda(t) = l0 * exp(g(x(t), t))  (non-PH)

Censoring:
  * independent: censoring time independent of the latent risk given covariates
  * informative: high-risk units are pulled from service earlier (dependent censoring),
    which is exactly the regime CA-CTNS is designed to exploit.

Everything is seeded; the generator returns both the OBSERVED survival data and the
GROUND-TRUTH survival curves so that synthetic ground-truth recovery can be scored.
"""
from __future__ import annotations
import numpy as np


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _cum_trapz(y, x):
    """Cumulative trapezoidal integral along axis=1. y,x: [N,L] -> [N,L]."""
    d = np.diff(x, axis=1)
    areas = 0.5 * (y[:, 1:] + y[:, :-1]) * d
    out = np.zeros_like(y)
    out[:, 1:] = np.cumsum(areas, axis=1)
    return out


def _true_hazard(scenario, X, t):
    """Return true hazard lambda[N,L] from telemetry X[N,L,C] and grid t[L]."""
    N, L, C = X.shape
    x0, x1, x2, x3 = X[..., 0], X[..., 1], X[..., 2], X[..., 3]
    l0 = 0.8
    if scenario == "S1":  # nonlinear proportional hazards (risk constant in time)
        r = np.sin(np.pi * x0) + 0.5 * x1 ** 2 - 0.7 * x2
        r = r[:, :1] * np.ones((1, L))           # use baseline-time covariates -> PH
        lam = l0 * np.exp(0.6 * r)
    elif scenario == "S2":  # time-varying covariate effects
        bt = np.stack([np.cos(np.pi * t), np.sin(np.pi * t),
                       0.5 * np.ones_like(t), -0.5 * np.ones_like(t)], axis=1)  # [L,4]
        r = (X * bt[None, :, :]).sum(axis=2)     # beta(t).x(t)
        lam = l0 * np.exp(0.6 * r)
    elif scenario == "S3":  # non-proportional, time x covariate interaction
        r = 1.2 * x0 * t[None, :] + 0.8 * np.sin(2 * np.pi * t)[None, :] - 0.4 * x1 * (1 - t[None, :])
        lam = l0 * np.exp(0.6 * r)
    else:
        raise ValueError(scenario)
    return np.clip(lam, 1e-4, 50.0)


def make_synthetic(n=600, scenario="S2", censoring=0.4, informative=False,
                   L=25, seed=0, dependence=1.0):
    """Generate one synthetic cohort.

    Returns a dict of numpy arrays:
      control  [N,L,Cc]  control path for the CDE (telemetry + time + dt-since-obs + mask)
      telem    [N,L,4]   linearly-interpolated observed telemetry (model input view)
      t        [L]       shared time grid on [0,1]
      obs_idx  [N]       index of the observed time on the grid (= min(T,C))
      y        [N]       observed time in (0,1]
      delta    [N]       event indicator (1 event, 0 right-censored)
      S_true   [N,L]     ground-truth survival curve (for synthetic recovery)
      achieved_censoring  float
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, L)

    # --- latent-driven multivariate telemetry (4 channels) --------------------
    phase = rng.uniform(0, 2 * np.pi, size=(n, 4))
    freq = rng.uniform(1.0, 3.0, size=(n, 4))
    amp = rng.normal(0.0, 1.0, size=(n, 4))
    base = rng.normal(0.0, 0.6, size=(n, 4))
    X = (base[:, None, :]
         + amp[:, None, :] * np.sin(freq[:, None, :] * (2 * np.pi * t[None, :, None]) + phase[:, None, :]))
    X += rng.normal(0.0, 0.15, size=X.shape)     # measurement noise
    X = X.astype(np.float64)

    # --- true hazard, cumulative hazard, survival -----------------------------
    lam = _true_hazard(scenario, X, t)           # [N,L]
    Lam = _cum_trapz(lam, np.broadcast_to(t, (n, L)))
    S_true = np.exp(-Lam)

    # --- sample continuous event times by inverse-transform on the grid -------
    u = rng.uniform(1e-6, 1.0, size=n)
    target = -np.log(u)                          # event when Lam(t) crosses target
    reached = Lam[:, -1] >= target
    T = np.full(n, 1.0)
    for i in range(n):
        if reached[i]:
            k = int(np.searchsorted(Lam[i], target[i]))
            T[i] = t[min(k, L - 1)]

    # --- censoring times (tuned to hit the target censoring fraction) ---------
    if informative and dependence > 0:
        r_scalar = np.log(lam[:, 0] + 1e-6)      # proxy for unit health at start
        z = (r_scalar - r_scalar.mean()) / (r_scalar.std() + 1e-6)
        # dependence=0 -> modifier 1 (independent); larger -> risky units censored earlier.
        modifier = np.clip(np.exp(-0.8 * dependence * z), 0.2, 3.0)
    else:
        modifier = np.ones(n)                    # independent censoring
    base_c = rng.uniform(0.05, 1.0, size=n) * modifier

    def frac_censored(scale):
        C = np.clip(base_c * scale, 1e-3, 1.0)
        return float(np.mean(~((T <= C) & reached)))

    lo, hi = 0.05, 8.0
    for _ in range(40):                          # bisection on censoring fraction
        mid = 0.5 * (lo + hi)
        if frac_censored(mid) > censoring:
            lo = mid                              # too much censoring -> larger C
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    C = np.clip(base_c * scale, 1e-3, 1.0)

    event = (T <= C) & reached
    y = np.where(event, T, np.minimum(C, 1.0))
    delta = event.astype(np.float64)
    obs_idx = np.clip(np.searchsorted(t, y), 0, L - 1)
    achieved = float(1.0 - delta.mean())

    # --- build the OBSERVED irregular view + CDE control path -----------------
    # randomly drop ~35% of grid points per subject (irregular sampling), then
    # carry-forward + linear interpolate, and expose missingness as signal.
    keep = rng.uniform(size=(n, L)) > 0.35
    keep[:, 0] = True
    telem = np.array(X)
    dt_since = np.zeros((n, L))
    for i in range(n):
        last_v = X[i, 0].copy()
        last_t = 0.0
        for k in range(L):
            if keep[i, k]:
                last_v = X[i, k].copy()
                last_t = t[k]
                dt_since[i, k] = 0.0
            else:
                telem[i, k] = last_v             # carry forward (piecewise-constant control)
                dt_since[i, k] = t[k] - last_t
            if k > obs_idx[i]:
                telem[i, k] = telem[i, obs_idx[i]]   # freeze after observed time (no leakage)
                dt_since[i, k] = dt_since[i, obs_idx[i]]

    time_ch = np.broadcast_to(t, (n, L))[..., None]
    mask_ch = keep.astype(np.float64)[..., None]
    control = np.concatenate([telem, time_ch, dt_since[..., None], mask_ch], axis=2)

    return dict(
        control=control.astype(np.float32),
        telem=telem.astype(np.float32),
        t=t.astype(np.float32),
        obs_idx=obs_idx.astype(np.int64),
        y=y.astype(np.float32),
        delta=delta.astype(np.float32),
        S_true=S_true.astype(np.float32),
        achieved_censoring=achieved,
        scenario=scenario,
        informative=informative,
    )


def train_val_test_split(data, fracs=(0.7, 0.15, 0.15), seed=0):
    """Component-level chronological-agnostic random split (subjects are i.i.d. units)."""
    n = data["control"].shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_tr = int(fracs[0] * n)
    n_va = int(fracs[1] * n)
    idx = {"train": perm[:n_tr], "val": perm[n_tr:n_tr + n_va], "test": perm[n_tr + n_va:]}
    out = {}
    for split, ids in idx.items():
        out[split] = {k: (v[ids] if isinstance(v, np.ndarray) and v.shape and v.shape[0] == n else v)
                      for k, v in data.items()}
    return out
