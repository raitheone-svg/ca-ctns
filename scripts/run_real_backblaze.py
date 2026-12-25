#!/usr/bin/env python3
"""Real-data experiment on Backblaze Drive Stats (landmark design, multi-model pooling).

Backblaze Drive Stats is public and free under the MIT License (cite Backblaze):
  https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data

LANDMARK DESIGN (no leakage): every drive contributes the SAME fixed covariate
window (the first --landmark_days days from entry); we predict time-to-failure
AFTER the landmark. Equal-length inputs remove the observation-window-length
leakage that otherwise inflates concordance toward 1.0.

POOLING: real failures are rare, so a single drive model yields too few events to
separate methods. Pass --pool_topk K to pool the K models with the most failures,
or --models "A,B,C" for an explicit set. Covariates are standardized PER MODEL
before pooling so different drive families are on a common scale.

Usage:
  python scripts/run_real_backblaze.py --data_dir data/bb_pool --pool_topk 8
  python scripts/run_real_backblaze.py --data_dir data/bb_pool --models ST16000NM001G,ST12000NM0008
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


def _records_for_model(gm, smart_cols, L, grid, W, win_days, Hn,
                       standardize_on="all", seed=0, train_frac=0.70):
    """Build landmark records for one drive model, covariates standardized within model.

    standardize_on: 'all'   -> per-model mean/sd over every drive of this model
                              (label-free, transductive; the headline setting).
                    'train' -> per-model mean/sd over a seeded `train_frac` subsample
                              only, so no held-out covariate enters the statistics.
    Only covariate means/variances are used (never labels), so neither setting can
    leak the outcome; 'train' is the stricter, leakage-proof preprocessing option.
    """
    recs = []  # (is_event, T_future, res[L,C])
    cnt = {"total": 0, "short_span": 0, "few_obs": 0, "early_fail": 0}
    for _, g in gm.groupby("serial_number"):
        cnt["total"] += 1
        didx = g["didx"].to_numpy()
        elapsed = (didx - didx.min()).astype(float)
        failv = g["failure"].to_numpy()
        is_event = bool((failv == 1).any())
        if elapsed.max() < W:
            cnt["short_span"] += 1
            if is_event:
                cnt["early_fail"] += 1        # failed before the landmark window closed
            continue
        in_win = elapsed <= W
        if int(in_win.sum()) < 3:
            cnt["few_obs"] += 1
            continue
        if is_event:
            fe = float(elapsed[int(np.argmax(failv == 1))])
            if fe <= W:                       # failed during the covariate window -> exclude
                cnt["early_fail"] += 1
                continue
            T_future = fe - W
        else:
            T_future = float(elapsed.max()) - W
        feat = g[smart_cols].fillna(0.0).to_numpy(dtype=float)[in_win]
        el = elapsed[in_win]
        res = np.stack([np.interp(win_days, el, feat[:, j]) for j in range(feat.shape[1])], axis=1)
        recs.append((is_event, T_future, res))
    if recs:                                  # per-model standardization
        allres = np.stack([r[2] for r in recs])
        if standardize_on == "train" and len(recs) >= 5:
            # estimate mean/sd from a seeded train_frac subsample only (no held-out
            # covariate enters the statistics); labels are never used either way.
            rng_s = np.random.default_rng(seed)
            n_tr = max(1, int(round(train_frac * len(recs))))
            tr_ids = rng_s.permutation(len(recs))[:n_tr]
            flat = allres[tr_ids].reshape(-1, allres.shape[2])
        else:
            flat = allres.reshape(-1, allres.shape[2])
        mu, sd = flat.mean(0), flat.std(0) + 1e-6
        recs = [(e, t, (r - mu) / sd) for (e, t, r) in recs]
    return recs, cnt


def load_backblaze(data_dir, models, smart_cols, max_drives=8000, L=25, seed=0,
                   landmark_days=30, model_covariate=False, standardize_on="all",
                   representative=False):
    try:
        import pandas as pd
    except ImportError:
        sys.exit("pandas is required: pip install pandas")
    files = _find_csvs(data_dir)
    if not files:
        sys.exit(f"No CSVs under {data_dir}. Preprocess the raw data first (see repo README).")

    keep = ["date", "serial_number", "model", "failure"] + smart_cols
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, usecols=lambda c: c in keep)
        except Exception:
            df = pd.read_csv(f); df = df[[c for c in keep if c in df.columns]]
        frames.append(df)
    data = pd.concat(frames, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"])
    data["didx"] = (data["date"] - data["date"].min()).dt.days

    fail_by_model = data.groupby("model")["failure"].sum().sort_values(ascending=False)
    if models:
        sel = [m for m in models if m in set(data["model"].unique())]
        missing = [m for m in models if m not in sel]
        if missing:
            print(f"WARNING: not in data, skipped: {missing}")
    else:
        sel = list(fail_by_model.index[:1])
    if not sel:
        top = fail_by_model.head(15)
        sys.exit("None of the requested models are present. Models with most failures here:\n" +
                 "\n".join(f"  {m:20s} {int(c):>6d} failures" for m, c in top.items()))
    print("Pooling models (failures in data):")
    for m in sel:
        print(f"  {m:20s} {int(fail_by_model.get(m, 0)):>6d} failures")

    W = int(landmark_days)
    H_total = max(int(data["didx"].max()), W + 1)
    Hn = max(H_total - W, 1)
    grid = np.linspace(0.0, 1.0, L)
    win_days = grid * W

    all_recs = []          # (is_event, T_future, res, model)
    excl = {"total": 0, "short_span": 0, "few_obs": 0, "early_fail": 0}
    for m in sel:
        gm = data[data["model"] == m].sort_values(["serial_number", "didx"])
        recs_m, cnt_m = _records_for_model(gm, smart_cols, L, grid, W, win_days, Hn,
                                           standardize_on=standardize_on, seed=seed)
        for k in excl:
            excl[k] += cnt_m[k]
        for (e, t, r) in recs_m:
            all_recs.append((e, t, r, m))

    rng = np.random.default_rng(seed)
    ev = [r for r in all_recs if r[0]]
    ce = [r for r in all_recs if not r[0]]
    if representative:
        # Representative-sample check: draw max_drives uniformly from ALL landmark
        # survivors, preserving the NATURAL (fleet-level) failure prevalence instead
        # of keeping every failure. Verifies the ranking holds near true prevalence
        # (far fewer events, so lower power -- see note printed below).
        pool = list(all_recs)
        if len(pool) > max_drives:
            pool = [pool[i] for i in rng.choice(len(pool), size=max_drives, replace=False)]
        recs = pool
    else:
        n_ctrl = max(0, max_drives - len(ev))
        if len(ce) > n_ctrl:
            ce = [ce[i] for i in rng.choice(len(ce), size=n_ctrl, replace=False)]
        recs = ev + ce
    if not recs:
        sys.exit(f"No drives survived the {W}-day landmark. Try a smaller --landmark_days.")
    if representative:
        print(f"  [representative mode] natural-prevalence draw of {len(recs)} drives "
              f"(events kept at fleet rate, not all-failures); expect few events and lower power.")

    controls, obs_idx, ys, deltas, mdl = [], [], [], [], []
    for is_event, T_future, res, m in recs:
        y = min(1.0, max(T_future, 0.0) / Hn)
        controls.append(res)
        obs_idx.append(int(np.clip(np.searchsorted(grid, y), 0, L - 1)))
        ys.append(y); deltas.append(1.0 if is_event else 0.0); mdl.append(m)

    res = np.asarray(controls, np.float64)
    N, Lg, C = res.shape
    extra = np.concatenate([np.broadcast_to(grid[:, None], (N, Lg, 1)),
                            np.zeros((N, Lg, 1)), np.ones((N, Lg, 1))], axis=2)
    control = np.concatenate([res, extra], axis=2).astype(np.float32)
    if model_covariate and len(sel) > 1:          # model-conditioned ablation
        midx = {m: i for i, m in enumerate(sel)}
        oh = np.zeros((N, len(sel)), np.float32)
        for i, m in enumerate(mdl):
            oh[i, midx[m]] = 1.0
        oh = np.broadcast_to(oh[:, None, :], (N, Lg, len(sel)))
        control = np.concatenate([control, oh], axis=2).astype(np.float32)
        print(f"  model-conditioned: appended {len(sel)} one-hot channels")
    deltas = np.asarray(deltas, np.float32)
    from collections import Counter
    ev_by_model = Counter(mdl[i] for i in range(N) if deltas[i] == 1)
    out = dict(control=control, telem=res.astype(np.float32), t=grid.astype(np.float32),
               obs_idx=np.asarray(obs_idx, np.int64), y=np.asarray(ys, np.float32),
               delta=deltas, model_id=np.asarray(mdl), S_true=None,
               achieved_censoring=float(1 - deltas.mean()),
               horizon_days=Hn, landmark_days=W, models=sel,
               events_by_model={k: int(v) for k, v in ev_by_model.items()},
               excluded=excl)
    print(f"Loaded {N} drives from {len(sel)} model(s) (landmark {W} d, future horizon {Hn} d): "
          f"events={int(deltas.sum())} ({100*deltas.mean():.2f}%), "
          f"censoring={out['achieved_censoring']:.3f}")
    print("  events by model:", out["events_by_model"])
    print(f"  landmark W={W}d excluded: {excl['short_span']} drives with span<W "
          f"({excl['early_fail']} of them failed before the landmark), "
          f"{excl['few_obs']} with <3 in-window obs; of {excl['total']} candidate drives.")
    if int(deltas.sum()) < 25:
        print("WARNING: few post-landmark events. Add models (--pool_topk), quarters, or lower --landmark_days.")
    return out


def main():
    from ca_ctns.synthetic import train_val_test_split
    from ca_ctns.models import CA_CTNS
    from ca_ctns.train import train_model, predict_survival
    from ca_ctns.metrics import evaluate, stratified_concordance
    from ca_ctns.conformal import conformal_lower_bound
    from ca_ctns.config import MODEL_ZOO

    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/bb_pool")
    ap.add_argument("--model", default="ST16000NM001G", help="single model (back-compat)")
    ap.add_argument("--models", default="", help="comma-separated list of models to pool")
    ap.add_argument("--pool_topk", type=int, default=0, help="pool the K models with most failures")
    ap.add_argument("--max_drives", type=int, default=8000)
    ap.add_argument("--landmark_days", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--L", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model_covariate", action="store_true",
                    help="append a one-hot drive-model channel (model-conditioned ablation)")
    ap.add_argument("--standardize_on", choices=["all", "train"], default="all",
                    help="per-model covariate scaling from all drives (default) or a seeded train subsample only")
    ap.add_argument("--representative", action="store_true",
                    help="draw a representative sample at natural fleet prevalence (no keep-all-failures subsampling)")
    ap.add_argument("--out", default="results_backblaze")
    args = ap.parse_args()

    if args.models:
        models = [m.strip() for m in args.models.split(",") if m.strip()]
    elif args.pool_topk:
        models = None       # resolved to top-K inside loader after counting
    else:
        models = [args.model]

    # when pool_topk is set, peek at failure counts to choose models
    if args.pool_topk:
        import pandas as pd
        tmp = pd.concat([pd.read_csv(f, usecols=lambda c: c in {"model", "failure"})
                         for f in _find_csvs(args.data_dir)], ignore_index=True)
        models = list(tmp.groupby("model")["failure"].sum().sort_values(ascending=False)
                      .index[:args.pool_topk])

    data = load_backblaze(args.data_dir, models, DEFAULT_SMART, args.max_drives,
                          args.L, args.seed, args.landmark_days, args.model_covariate,
                          standardize_on=args.standardize_on, representative=args.representative)
    if int(data["delta"].sum()) < 2:
        sys.exit("Fewer than 2 post-landmark events; cannot evaluate. Add models or lower --landmark_days.")
    splits = train_val_test_split(data, seed=args.seed)
    results = {"meta": {"dataset": "Backblaze", "models": data["models"],
                        "n_drives": int(len(data["y"])), "events": int(data["delta"].sum()),
                        "events_by_model": data["events_by_model"],
                        "censoring": data["achieved_censoring"],
                        "landmark_days": data["landmark_days"],
                        "future_horizon_days": data["horizon_days"],
                        "excluded_by_landmark": data["excluded"],
                        "model_covariate": bool(args.model_covariate)},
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
        if "model_id" in splits["test"]:
            strat = stratified_concordance(S, data["t"], splits["test"]["y"],
                                           splits["test"]["delta"], splits["test"]["model_id"])
            m["strat_macro_harrell"] = strat.get("macro_harrell_c", float("nan"))
            m["strat_macro_uno"] = strat.get("macro_uno_c", float("nan"))
            m["strat_macro_antolini"] = strat.get("macro_antolini_c", float("nan"))
            m["strat_n_groups"] = strat.get("n_groups", 0)
            m["strat_per_model"] = strat["per_model"]
            from ca_ctns.metrics import concordance_decomposition
            m["decomposition"] = concordance_decomposition(
                S, data["t"], splits["test"]["y"], splits["test"]["delta"],
                splits["test"]["model_id"])
        results["results"][name] = m
        sh = m.get("strat_macro_harrell", float("nan"))
        print(f"{name:34s} Harrell-C={m['harrell_c']:.3f} (within-model {sh:.3f}) "
              f"Uno-C={m['uno_c']:.3f} Antolini-C={m['antolini_c']:.3f} "
              f"IBS={m['ibs']:.4f} cov@90={m['cov@90']}")
        if "decomposition" in m:
            d = m["decomposition"]
            print(f"{'':34s} decomp: pooled={d['pooled_harrell_c']:.3f} = "
                  f"w_within({d['w_within']:.3f})*within_pair({d['within_pair_harrell_c']:.3f}) + "
                  f"w_between({d['w_between']:.3f})*between({d['between_harrell_c']:.3f}) "
                  f"[check={d['identity_check']:.3f}]")

    os.makedirs(args.out, exist_ok=True)
    json.dump(results, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)
    print(f"\nWrote {args.out}/metrics.json")


if __name__ == "__main__":
    main()
