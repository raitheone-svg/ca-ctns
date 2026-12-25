"""Encoders, hazard heads and the CA-CTNS model.

Continuous-time latent state:
    dz(t) = f_theta(z(t)) dX(t)          (neural controlled differential equation)
solved with an explicit Euler (Riemann-Stieltjes) step over the control path X,
z_{k+1} = z_k + f_theta(z_k) . (X_{k+1} - X_k).

Hazard (event) and, optionally, the observation/censoring intensity are read off
the SHARED latent path z(t). Sharing the state is what makes censoring INFORMATIVE:
the same history that drives the failure hazard drives the chance of being pulled
from service, so censoring is dependent on the latent risk, not independent.
"""
from __future__ import annotations
import torch
import torch.nn as nn


# --------------------------------------------------------------------------- encoders
class NCDEEncoder(nn.Module):
    """Neural CDE latent-state encoder (Euler solve over the control path)."""

    def __init__(self, in_ch, hidden, width=48):
        super().__init__()
        self.hidden, self.in_ch = hidden, in_ch
        self.init = nn.Sequential(nn.Linear(in_ch, width), nn.Tanh(), nn.Linear(width, hidden))
        last = nn.Linear(width, hidden * in_ch)
        nn.init.zeros_(last.bias); last.weight.data.mul_(0.1)   # small, stable init
        self.field = nn.Sequential(nn.Linear(hidden, width), nn.Tanh(), last)

    def forward(self, X):                       # X: [B,L,C]
        B, L, C = X.shape
        z = self.init(X[:, 0, :])               # z_0 (unsquashed state)
        zs = [z]
        for k in range(L - 1):
            dX = X[:, k + 1, :] - X[:, k, :]                 # [B,C]
            field = torch.tanh(self.field(z)).view(B, self.hidden, C)  # bounded vector field
            dz = torch.bmm(field, dX.unsqueeze(-1)).squeeze(-1)
            z = z + dz                           # state evolves freely; dynamics are Lipschitz
            zs.append(z)
        return torch.stack(zs, dim=1)            # [B,L,H]


class GRUEncoder(nn.Module):
    """Discrete recurrent encoder (ablation A2: NCDE -> GRU)."""

    def __init__(self, in_ch, hidden, width=48):
        super().__init__()
        self.rnn = nn.GRU(in_ch, hidden, batch_first=True)

    def forward(self, X):
        out, _ = self.rnn(X)
        return out                               # [B,L,H]


class MLPEncoder(nn.Module):
    """Per-timestep MLP with no temporal mixing (ablation A1: NCDE -> MLP)."""

    def __init__(self, in_ch, hidden, width=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_ch, width), nn.Tanh(), nn.Linear(width, hidden))

    def forward(self, X):
        return torch.tanh(self.net(X))           # [B,L,H]


ENCODERS = {"ncde": NCDEEncoder, "gru": GRUEncoder, "mlp": MLPEncoder}


# --------------------------------------------------------------------------- hazard heads
class NonlinearHazard(nn.Module):
    """lambda(t) = softplus(g_theta(z(t), phi(t)))  -- fully nonlinear readout."""

    def __init__(self, hidden, width=48):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden + 2, width), nn.Tanh(),
                                 nn.Linear(width, width), nn.Tanh(), nn.Linear(width, 1))

    def forward(self, z, t):                     # z:[B,L,H]  t:[L]
        B, L, _ = z.shape
        tb = torch.stack([t, torch.sin(3.1416 * t)], dim=-1)[None].expand(B, L, 2)
        h = torch.cat([z, tb], dim=-1)
        return torch.nn.functional.softplus(self.net(h)).squeeze(-1) + 1e-5   # [B,L]


class LogLinearHazard(nn.Module):
    """lambda(t) = exp(w.z(t) + c.phi(t)) -- Bleistein-style log-linear intensity."""

    def __init__(self, hidden, width=48):
        super().__init__()
        self.lin = nn.Linear(hidden + 2, 1)

    def forward(self, z, t):
        B, L, _ = z.shape
        tb = torch.stack([t, torch.sin(3.1416 * t)], dim=-1)[None].expand(B, L, 2)
        h = torch.cat([z, tb], dim=-1)
        return torch.exp(self.lin(h).clamp(-8, 4)).squeeze(-1) + 1e-5


HAZARDS = {"nonlinear": NonlinearHazard, "loglinear": LogLinearHazard}


# --------------------------------------------------------------------------- full model
class CA_CTNS(nn.Module):
    """Censoring-Aware Continuous-Time Neural Survival network.

    encoder      : 'ncde' | 'gru' | 'mlp'
    hazard       : 'nonlinear' | 'loglinear'
    informative  : if True, also model the observation/censoring intensity on the
                   shared latent state (dependent censoring); this is the CA-CTNS delta.
    """

    def __init__(self, in_ch, hidden=24, encoder="ncde", hazard="nonlinear",
                 informative=True, width=48, freeze_state=False):
        super().__init__()
        self.encoder = ENCODERS[encoder](in_ch, hidden, width)
        self.event = HAZARDS[hazard](hidden, width)
        self.informative = informative
        self.cens = HAZARDS[hazard](hidden, width) if informative else None
        # freeze_state=True -> read the whole post-landmark hazard off the FINAL
        # within-window state z(W) (reviewer's frozen-landmark-state formulation);
        # False -> the progressive readout z(s), s=tau/H (default/headline).
        self.freeze_state = freeze_state
        self.cfg = dict(in_ch=in_ch, hidden=hidden, encoder=encoder,
                        hazard=hazard, informative=informative, width=width,
                        freeze_state=freeze_state)

    def forward(self, control, t):
        z = self.encoder(control)                # [B,L,H]
        if self.freeze_state:                    # use final landmark state for all t
            z = z[:, -1:, :].expand(-1, z.shape[1], -1).contiguous()
        lam_e = self.event(z, t)                 # [B,L]
        lam_c = self.cens(z, t) if self.informative else None
        return lam_e, lam_c

    @staticmethod
    def cumhaz(lam, t):
        """Cumulative hazard by trapezoid along the grid. lam:[B,L] t:[L] -> [B,L]."""
        d = (t[1:] - t[:-1])[None]
        areas = 0.5 * (lam[:, 1:] + lam[:, :-1]) * d
        out = torch.zeros_like(lam)
        out[:, 1:] = torch.cumsum(areas, dim=1)
        return out

    def survival_curve(self, control, t):
        lam_e, _ = self.forward(control, t)
        return torch.exp(-self.cumhaz(lam_e, t))     # [B,L]
