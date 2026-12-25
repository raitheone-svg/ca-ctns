"""Training loop (Adam + early stopping on validation loss)."""
from __future__ import annotations
import numpy as np
import torch
from .losses import total_loss


def to_tensors(split):
    keys = ["control", "telem", "y", "delta"]
    out = {k: torch.as_tensor(split[k]) for k in keys}
    out["obs_idx"] = torch.as_tensor(split["obs_idx"]).long()
    return out


def iterate_minibatches(n, bs, rng):
    idx = rng.permutation(n)
    for s in range(0, n, bs):
        yield idx[s:s + bs]


def train_model(model, splits, t, epochs=60, lr=3e-3, batch_size=128,
                cal_w=0.3, patience=12, seed=0, verbose=False, cens_weight=1.0):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    t_t = torch.as_tensor(t)
    tr = to_tensors(splits["train"])
    va = to_tensors(splits["val"])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    n = tr["control"].shape[0]
    best_val, best_state, bad = float("inf"), None, 0
    history = []
    for ep in range(epochs):
        model.train()
        for ids in iterate_minibatches(n, batch_size, rng):
            batch = {k: v[ids] for k, v in tr.items()}
            opt.zero_grad()
            loss, _ = total_loss(model, batch, t_t, cal_w=cal_w, cens_weight=cens_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vloss, vparts = total_loss(model, va, t_t, cal_w=cal_w, cens_weight=cens_weight)
            vloss = float(vloss)
        history.append({"epoch": ep, "val_loss": vloss, **vparts})
        if verbose and ep % 10 == 0:
            print(f"  epoch {ep:3d}  val_loss={vloss:.4f}  nll={vparts['nll']:.4f}")
        if vloss < best_val - 1e-4:
            best_val, best_state, bad = vloss, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_survival(model, split, t):
    model.eval()
    x = torch.as_tensor(split["control"])
    S = model.survival_curve(x, torch.as_tensor(t))
    return S.numpy()
