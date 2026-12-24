#!/usr/bin/env python3
"""Real-data experiment on the Backblaze Drive Stats dataset.

Backblaze Drive Stats is public and free under the MIT License (cite Backblaze):
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

Get the data first (one quarter, several GB of daily CSVs):
  bash scripts/get_backblaze.sh Q1 2025      # -> data/backblaze/*.csv
Then run:
  python scripts/run_real_backblaze.py --data_dir data/backblaze --model ST16000NM001G

Each daily CSV has: date, serial_number, model, capacity_bytes, failure, and
~130 raw/normalized SMART columns. We build one right-censored survival
trajectory per drive: covariates = selected SMART raw series over the drive's
observed days, event = failure==1, right-censored = drive still present at the
last date (or leaving the fleet) without a failure flag. No results are
fabricated: without the data the script tells you how to get it and exits.
"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_SMART = ["smart_5_raw", "smart_187_raw", "smart_188_raw",
                 "smart_197_raw", "smart_198_raw", "smart_9_raw"]


def _find_csvs(data_dir):
    files = sorted(set(glob.glob(os.path.join(data_dir, "*.csv")) +
                       glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)))
    return files


def load_backblaze(data_dir, model, smart_cols, max_drives=4000, L=25):
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required: pip install pandas")
    files = _find_csvs(data_dir)
    if not files:
        sys.exit(f"No CSVs found under {data_dir}. Run: bash scripts/get_backblaze.sh Q1 2025")

    keep_cols = ["date", "serial_number", "model", "failure"] + smart_cols
    frames, model_counts = [], {}
    for f in files:
        try:
            df = pd.read_csv(f, usecols=lambda c: c in keep_cols)
        except Exception:
            df = pd.read_csv(f)
            df = df[[c for c in keep_cols if c in df.columns]]
        if "model" in df.columns:
            for m, c in df["model"].value_counts().items():
                model_counts[m] = model_counts.get(m, 0) + int(c)
        frames.append(df[df["model"] == model])

    data = pd.concat(frames, ignore_index=True) if frames else None
    if data is None or len(data) == 0:
        top = sorted(model_counts.items(), key=lambda kv: -kv[1])[:15]
        msg = "\n".join(f"  {m:20s} {c:>10,d} rows" for m, c in top)
        sys.exit(f"No rows for model '{model}'. Most common models in this data:\n{msg}\n"
                 f"Re-run with --model <one of the above>.")

    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["serial_number", "date"])

    serials = data["serial_number"].unique()
    rng = np.random.default_rng(0)
    if len(serials) > max_drives:
        serials = rng.choice(serials, size=max_drives, replace=False)

    grid = np.linspace(0.0, 1.0, L)
    controls, telems, obs_idx, ys, deltas = [], [], [], [], []
    by_serial = dict(tuple(data.groupby("serial_number")))

    for s in serials:
        g = by_serial[s]
        days = (g["date"] - g["date"].min()).dt.days.values.astype(float)
        if len(days) < 3:
            continue
        span = max(days.max(), 1.0)
        tnorm = days / span
        feat = g[smart_cols].fillna(0.0).values.astype(float)
        res = np.stack([np.interp(grid, tnorm, feat[:, j]) for j in range(feat.shape[1])], axis=1)
        res = (res - res.mean(0)) / (res.std(0) + 1e-6)
        failed = int(g["failure"].max()) == 1
        y = 1.0 if not failed else min(1.0, (days.max() + 1) / span)
        oi = int(np.clip(np.searchsorted(grid, y), 0, L - 1))
        ctrl = np.concatenate([res, grid[:, None], np.zeros((L, 1)), np.ones((L, 1))], axis=1)
        controls.append(ctrl); telems.append(res)
        obs_idx.append(oi); ys.append(y); deltas.append(1.0 if failed else 0.0)

    out = dict(
        control=np.asarray(controls, np.float32),
        telem=np.asarray(telems, np.float32),
        t=grid.astype(np.float32),
        obs_idx=np.asarray(obs_idx, np.int64),
        y=np.asarray(ys, np.float32),
        delta=np.asarray(deltas, np.float32),
        S_true=None,
        achieved_censoring=float(1.0 - np.mean(deltas)),
    )
    print(f"Loaded {len(ys)} drives for {model}: "
          f"events={int(np.sum(deltas))} ({100*np.mean(deltas):.1f}%), "
          f"censoring={out['achieved_censoring']:.3f}")
    if int(np.sum(deltas)) < 10:
        print("WARNING: very few failures in this subset; metrics will be noisy. "
              "Use a larger --max_drives, more days, or a higher-failure model.")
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
    ap.add_argument("--model", default="ST16000NM001G",
                    help="drive model to analyze; if absent the script lists available models")
    ap.add_argument("--max_drives", type=int, default=4000)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--L", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results_backblaze")
    args = ap.parse_args()

    data = load_backblaze(args.data_dir, args.model, DEFAULT_SMART, args.max_drives, args.L)
    splits = train_val_test_split(data, seed=args.seed)
    results = {"meta": {"dataset": "Backblaze", "model": args.model,
                        "n_drives": int(len(data["y"])),
                        "events": int(data["delta"].sum()),
                        "censoring": data["achieved_censoring"]},
               "results": {}}
    for name, spec in MODEL_ZOO.items():
        model = CA_CTNS(in_ch=data["control"].shape[2], hidden=32,
                        encoder=spec["encoder"], hazard=spec["hazard"],
                        informative=spec["informative"])
        model, _ = train_model(model, splits, data["t"], epochs=args.epochs,
                               cal_w=spec["cal_w"], seed=args.seed)
        S = predict_survival(model, splits["test"], data["t"])
        m = evaluate(S, data["t"], splits["test"]["y"], splits["test"]["delta"])
        Sv = predict_survival(model, splits["val"], data["t"])
        conf = conformal_lower_bound(Sv, splits["val"], S, splits["test"], data["t"], alpha=0.1)
        m["cov@90"] = conf["coverage"]
        results["results"][name] = m
        print(f"{name:34s} Uno-C={m['uno_c']:.3f} IBS={m['ibs']:.3f} "
              f"D-cal p={m['dcal_p']:.3f} cov@90={conf['coverage']:.3f}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
