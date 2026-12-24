#!/usr/bin/env python3
"""Real-data experiment on the Backblaze Drive Stats dataset.

Backblaze Drive Stats is public and free under the MIT License (cite Backblaze):
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

Get the data first (one or more quarters of daily CSVs):
  bash scripts/get_backblaze.sh Q1 2025      # -> data/backblaze/*.csv
  bash scripts/get_backblaze.sh Q2 2025      # add more quarters for more failures
Then run:
  python scripts/run_real_backblaze.py --data_dir data/backblaze --model ST16000NM001G

Survival construction (right-censored):
  * time origin per drive = its first observed day in the window; horizon H =
    the longest observation span (days) in the cohort.
  * EVENT (delta=1): the drive has a failure==1 row; T = elapsed days to that row.
  * CENSORED (delta=0): no failure; C = elapsed days to its last observation.
  * y = T/H or C/H in (0,1]; covariates = selected SMART raw series interpolated
    onto a shared grid up to the observed time.
Failures are RARE, so we keep ALL failed drives and subsample only censored
drives — otherwise random sampling discards the events and metrics are undefined.
No results are fabricated.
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


def load_backblaze(data_dir, model, smart_cols, max_drives=6000, L=25, seed=0):
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required: pip install pandas")
    files = _find_csvs(data_dir)
    if not files:
        sys.exit(f"No CSVs under {data_dir}. Run: bash scripts/get_backblaze.sh Q1 2025")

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
    min_date = data["date"].min()
    data["didx"] = (data["date"] - min_date).dt.days
    data = data.sort_values(["serial_number", "didx"])

    # split serials into failed (keep all) and censored (subsample)
    fail_flag = data.groupby("serial_number")["failure"].max()
    failed = fail_flag[fail_flag == 1].index.to_numpy()
    censored = fail_flag[fail_flag == 0].index.to_numpy()
    rng = np.random.default_rng(seed)
    n_ctrl = max(0, max_drives - len(failed))
    if len(censored) > n_ctrl:
        censored = rng.choice(censored, size=n_ctrl, replace=False)
    keep_serials = set(failed.tolist()) | set(censored.tolist())
    data = data[data["serial_number"].isin(keep_serials)]

    H = max(int(data["didx"].max()), 1)                      # window span in days
    grid = np.linspace(0.0, 1.0, L)
    target_days = grid * H
    controls, obs_idx, ys, deltas = [], [], [], []
    for s, g in data.groupby("serial_number"):
        didx = g["didx"].to_numpy()
        elapsed = (didx - didx.min()).astype(float)
        if len(elapsed) < 3 or elapsed.max() < 1:
            continue
        feat = g[smart_cols].fillna(0.0).to_numpy(dtype=float)
        failv = g["failure"].to_numpy()
        is_event = bool((failv == 1).any())
        T = float(elapsed[int(np.argmax(failv == 1))]) if is_event else float(elapsed.max())
        y = min(1.0, max(T, 0.0) / H)
        res = np.stack([np.interp(target_days, elapsed, feat[:, j]) for j in range(feat.shape[1])], axis=1)
        controls.append(res)
        obs_idx.append(int(np.clip(np.searchsorted(grid, y), 0, L - 1)))
        ys.append(y); deltas.append(1.0 if is_event else 0.0)

    res = np.asarray(controls, np.float64)                   # [N,L,C] raw SMART
    mu, sd = res.reshape(-1, res.shape[2]).mean(0), res.reshape(-1, res.shape[2]).std(0) + 1e-6
    res = (res - mu) / sd
    N, Lg, C = res.shape
    time_ch = np.broadcast_to(grid[:, None], (N, Lg, 1))
    extra = np.concatenate([time_ch, np.zeros((N, Lg, 1)), np.ones((N, Lg, 1))], axis=2)
    control = np.concatenate([res, extra], axis=2).astype(np.float32)

    deltas = np.asarray(deltas, np.float32)
    out = dict(control=control, telem=res.astype(np.float32), t=grid.astype(np.float32),
               obs_idx=np.asarray(obs_idx, np.int64), y=np.asarray(ys, np.float32),
               delta=deltas, S_true=None, achieved_censoring=float(1 - deltas.mean()),
               horizon_days=H)
    print(f"Loaded {N} drives for {model} (horizon {H} d): events={int(deltas.sum())} "
          f"({100*deltas.mean():.2f}%), censoring={out['achieved_censoring']:.3f}")
    if int(deltas.sum()) < 25:
        print("WARNING: few events — metrics will be noisy or undefined. Download more "
              "quarters into data/backblaze/ (e.g. bash scripts/get_backblaze.sh Q2 2025).")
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
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--L", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_backblaze")
    args = ap.parse_args()

    data = load_backblaze(args.data_dir, args.model, DEFAULT_SMART, args.max_drives, args.L, args.seed)
    if int(data["delta"].sum()) < 2:
        sys.exit("Fewer than 2 events after loading; cannot evaluate. Add more quarters of data.")
    splits = train_val_test_split(data, seed=args.seed)
    results = {"meta": {"dataset": "Backblaze", "model": args.model,
                        "n_drives": int(len(data["y"])), "events": int(data["delta"].sum()),
                        "censoring": data["achieved_censoring"], "horizon_days": data["horizon_days"]},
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
        print(f"{name:34s} Uno-C={m['uno_c']:.3f} IBS={m['ibs']:.4f} "
              f"D-cal p={m['dcal_p']:.3f} cov@90={m['cov@90']}")

    os.makedirs(args.out, exist_ok=True)
    json.dump(results, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
