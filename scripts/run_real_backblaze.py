#!/usr/bin/env python3
"""Real-data experiment on the Backblaze Drive Stats dataset (landmark design).

Backblaze Drive Stats is public and free under the MIT License (cite Backblaze):
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

LEAKAGE NOTE (why this uses landmarking): if a drive's covariate path spans its
whole observed window, the path length/plateau encodes the outcome (events end at
failure, censored drives run to the horizon), and every model reads that off --
giving spuriously high concordance (0.95-0.999). To avoid this we use a LANDMARK
design: every drive contributes the SAME fixed covariate window (the first
--landmark_days days from entry), and we predict time-to-failure AFTER the
landmark. Equal-length inputs remove the length leakage; the remaining signal is
what the early SMART genuinely predicts.

Get the data first (small per-model CSVs):
  bash scripts/get_backblaze.sh Q1 2025 ST16000NM001G
Then:
  python scripts/run_real_backblaze.py --data_dir data/backblaze --model ST16000NM001G
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_SMART = ["smart_5_raw", "smart_187_raw", "smart_188_raw",
                 "smart_197_raw", "smart_198_raw", "smart_9_raw"]


def _find_csvs(data_dir):
    return sorted(set(glob.glob(os.path.join(data_dir, "*.csv")) +
                      glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)))


def load_backblaze(data_dir, model, smart_cols, max_drives=6000, L=25, seed=0,
                   landmark_days=30):
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required: pip install pandas")
    files = _find_csvs(data_dir)
    if not files:
        sys.exit(f"No CSVs under {data_dir}. Run: bash scripts/get_backblaze.sh Q1 2025 {model}")

    keep = ["date", "serial_number", "model", "failure"] + smart_cols
    frames, model_counts = [], {}
    for f in files:
        try:
            df = pd.read_csv(f, usecols=lambda c: c in keep)
        except Exception:
            df = pd.read_csv(f); df = df[[c for c in keep if c in df.columns]]
        if "model" in df.columns:
            for m, c in df["model"].value_counts().items():
                model_counts[m] = model_counts.get(m, 0) + int(c)
        frames.append(df[df["model"] == model])
    data = pd.concat(frames, ignore_index=True) if frames else None
    if data is None or len(data) == 0:
        top = sorted(model_counts.items(), key=lambda kv: -kv[1])[:15]
        sys.exit("No rows for model '%s'. Most common models here:\n%s\nRe-run with --model <one>." %
                 (model, "\n".join(f"  {m:20s} {c:>10,d} rows" for m, c in top)))

    data["date"] = pd.to_datetime(data["date"])
    data["didx"] = (data["date"] - data["date"].min()).dt.days
    data = data.sort_values(["serial_number", "didx"])

    W = int(landmark_days)
    H_total = max(int(data["didx"].max()), W + 1)
    Hn = max(H_total - W, 1)                      # future horizon after the landmark
    grid = np.linspace(0.0, 1.0, L)
    win_days = grid * W                           # covariate window axis [0, W]

    # keep all post-landmark events + subsample the rest (for balance/compute)
    recs = []                                     # (serial, is_event, T_future, elapsed, feat)
    for s, g in data.groupby("serial_number"):
        didx = g["didx"].to_numpy()
        elapsed = (didx - didx.min()).astype(float)
        if elapsed.max() < W:                     # not observed through the landmark window
            continue
        in_win = elapsed <= W
        if int(in_win.sum()) < 3:
            continue
        failv = g["failure"].to_numpy()
        is_event = bool((failv == 1).any())
        if is_event:
            fe = float(elapsed[int(np.argmax(failv == 1))])
            if fe <= W:                            # failed during the covariate window -> exclude
                continue
            T_future = fe - W
        else:
            T_future = float(elapsed.max()) - W    # censored this long after the landmark
        feat = g[smart_cols].fillna(0.0).to_numpy(dtype=float)
        recs.append((s, is_event, T_future, elapsed[in_win], feat[in_win]))

    rng = np.random.default_rng(seed)
    ev = [r for r in recs if r[1]]
    ce = [r for r in recs if not r[1]]
    n_ctrl = max(0, max_drives - len(ev))
    if len(ce) > n_ctrl:
        ce = [ce[i] for i in rng.choice(len(ce), size=n_ctrl, replace=False)]
    recs = ev + ce

    controls, obs_idx, ys, deltas = [], [], [], []
    for s, is_event, T_future, el, feat in recs:
        res = np.stack([np.interp(win_days, el, feat[:, j]) for j in range(feat.shape[1])], axis=1)
        y = min(1.0, max(T_future, 0.0) / Hn)
        controls.append(res)
        obs_idx.append(int(np.clip(np.searchsorted(grid, y), 0, L - 1)))
        ys.append(y); deltas.append(1.0 if is_event else 0.0)

    if not controls:
        sys.exit(f"No drives survived the {W}-day landmark. Try a smaller --landmark_days.")
    res = np.asarray(controls, np.float64)
    mu, sd = res.reshape(-1, res.shape[2]).mean(0), res.reshape(-1, res.shape[2]).std(0) + 1e-6
    res = (res - mu) / sd
    N, Lg, C = res.shape
    extra = np.concatenate([np.broadcast_to(grid[:, None], (N, Lg, 1)),
                            np.zeros((N, Lg, 1)), np.ones((N, Lg, 1))], axis=2)
    control = np.concatenate([res, extra], axis=2).astype(np.float32)

    deltas = np.asarray(deltas, np.float32)
    out = dict(control=control, telem=res.astype(np.float32), t=grid.astype(np.float32),
               obs_idx=np.asarray(obs_idx, np.int64), y=np.asarray(ys, np.float32),
               delta=deltas, S_true=None, achieved_censoring=float(1 - deltas.mean()),
               horizon_days=Hn, landmark_days=W)
    print(f"Loaded {N} drives for {model} (landmark {W} d, future horizon {Hn} d): "
          f"events={int(deltas.sum())} ({100*deltas.mean():.2f}%), "
          f"censoring={out['achieved_censoring']:.3f}")
    if int(deltas.sum()) < 25:
        print("WARNING: few post-landmark events. Add quarters, or lower --landmark_days.")
    return out


def main():
    from ca_ctns.synthetic import train_val_test_split
    from ca_ctns.models import CA_CTNS
    from ca_ctns.train import train_model, predict_survival
    from ca_ctns.metrics import evaluate
    from ca_ctns.conformal import conformal_lower_bound
    from ca_ctns.config import MODEL_ZOO

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/backblaze")
    ap.add_argument("--model", default="ST16000NM001G")
    ap.add_argument("--max_drives", type=int, default=6000)
    ap.add_argument("--landmark_days", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--L", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_backblaze")
    args = ap.parse_args()

    data = load_backblaze(args.data_dir, args.model, DEFAULT_SMART, args.max_drives,
                          args.L, args.seed, args.landmark_days)
    if int(data["delta"].sum()) < 2:
        sys.exit("Fewer than 2 post-landmark events; cannot evaluate. Add quarters or lower --landmark_days.")
    splits = train_val_test_split(data, seed=args.seed)
    results = {"meta": {"dataset": "Backblaze", "model": args.model,
                        "n_drives": int(len(data["y"])), "events": int(data["delta"].sum()),
                        "censoring": data["achieved_censoring"],
                        "landmark_days": data["landmark_days"], "future_horizon_days": data["horizon_days"]},
               "results": {}}
    for name, spec in MODEL_ZOO.items():
        model = CA_CTNS(in_ch=data["control"].shape[2], hidden=32, encoder=spec["encoder"],
                        hazard=spec["hazard"], informative=spec["informative"])
        model, _ = train_model(model, splits, data["t"], epochs=args.epochs,
                               cal_w=spec["cal_w"], seed=args.seed)
        S = predict_survival(model, splits["test"], data["t"])
        m = evaluate(S, data["t"], splits["test"]["y"], splits["test"]["delta"])
        Sv = predict_survival(model, splits["val"], data["t"])
        m["cov@90"] = conformal_lower_bound(Sv, splits["val"], S, splits["test"], data["t"], alpha=0.1)["coverage"]
        results["results"][name] = m
        print(f"{name:34s} Uno-C={m['uno_c']:.3f} Harrell-C={m['harrell_c']:.3f} "
              f"IBS={m['ibs']:.4f} D-cal p={m['dcal_p']:.3f} cov@90={m['cov@90']}")

    os.makedirs(args.out, exist_ok=True)
    json.dump(results, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
