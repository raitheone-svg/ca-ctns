"""Training objectives.

L_total = NLL  +  cal_w * IPCW_IBS

NLL   : right-censoring-aware negative log-likelihood. With `informative=True` the
        observation/censoring process contributes its own likelihood term on the
        shared latent state, i.e. dependent censoring.
IBS   : differentiable IPCW integrated Brier score -> makes the objective
        calibration-aware rather than discrimination-only.
"""
from __future__ import annotations
import torch
from .models import CA_CTNS


def km_censoring_survival(t, y, delta):
    """Kaplan-Meier estimate of the CENSORING survival G(t) on grid `t`.
    Treats censoring (delta==0) as the 'event'. Returns G[L], detached."""
    with torch.no_grad():
        L = t.shape[0]
        G = torch.ones(L, dtype=torch.float32)
        cur = 1.0
        for k in range(L):
            at_risk = (y >= t[k]).float().sum().item()
            cens_here = ((y == t[k]) & (delta == 0)).float().sum().item()
            if at_risk > 0 and cens_here > 0:
                cur *= (1.0 - cens_here / at_risk)
            G[k] = cur
        G = torch.clamp(G, min=0.05)             # avoid blow-up of inverse weights
    return G


def nll_survival(lam_e, lam_c, t, obs_idx, delta, informative, cens_weight=1.0):
    Lam_e = CA_CTNS.cumhaz(lam_e, t)
    B = lam_e.shape[0]
    ar = torch.arange(B)
    loglam_e_Y = torch.log(lam_e[ar, obs_idx] + 1e-8)
    ll = delta * loglam_e_Y - Lam_e[ar, obs_idx]
    if informative and lam_c is not None:
        Lam_c = CA_CTNS.cumhaz(lam_c, t)
        loglam_c_Y = torch.log(lam_c[ar, obs_idx] + 1e-8)
        # cens_weight (alpha) balances the censoring NLL term against the event term.
        ll = ll + cens_weight * ((1.0 - delta) * loglam_c_Y - Lam_c[ar, obs_idx])
    return -ll.mean()


def ipcw_ibs(S_grid, t, y, delta, G=None):
    """Differentiable IPCW integrated Brier score over the grid (excl. last point).
    S_grid:[B,L] predicted survival; returns a scalar in [0, ~1]."""
    if G is None:
        G = km_censoring_survival(t, y, delta)
    B, L = S_grid.shape
    y_ = y[:, None]
    delta_ = delta[:, None]
    tm = t[None, :]                              # [1,L]
    # G at Y_i (for early-event term) and at t_m (for survivor term)
    idx_y = torch.clamp(torch.searchsorted(t, y), 0, L - 1)
    G_y = G[idx_y][:, None]                       # [B,1]
    G_t = G[None, :]                              # [1,L]
    surv = (y_ > tm).float()                      # 1 if still alive at t_m
    early_event = ((y_ <= tm) & (delta_ == 1)).float()
    w_surv = surv / G_t
    w_early = early_event / G_y
    bs = w_surv * (1.0 - S_grid) ** 2 + w_early * (S_grid - 0.0) ** 2
    bs = bs[:, :-1].mean(dim=0)                   # average over subjects, per time
    d = (t[1:] - t[:-1])
    ibs = (bs * d).sum() / (t[-1] - t[0] + 1e-8)
    return ibs


def total_loss(model, batch, t, cal_w=0.3, cens_weight=1.0):
    lam_e, lam_c = model(batch["control"], t)
    nll = nll_survival(lam_e, lam_c, t, batch["obs_idx"], batch["delta"],
                       model.informative, cens_weight)
    if cal_w > 0:
        S = torch.exp(-CA_CTNS.cumhaz(lam_e, t))
        ibs = ipcw_ibs(S, t, batch["y"], batch["delta"])
    else:
        ibs = torch.tensor(0.0)
    return nll + cal_w * ibs, {"nll": float(nll.detach()), "ibs": float(ibs.detach())}
