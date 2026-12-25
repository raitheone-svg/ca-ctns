#!/usr/bin/env python3
"""Major Comment 1: canonical external baselines on the leakage-free landmark data.

Adds a tree-based baseline (Random Survival Forest, scikit-survival) and a
discrete-time neural baseline (DeepHit, pycox) on the SAME pooled Backblaze landmark
features used by the continuous-time models, scored with the SAME metrics (Harrell's,
within-model Harrell's, Uno's, Antolini's C, IPCW IBS). This lets the benchmark's
"simpler is better" claim stand against strong, widely used references rather than
reimplementations alone.

  pip install scikit-survival pycox torchtuples
  python scripts/run_baselines_classic.py --data_dir data/bb_pool --pool_topk 8 --seeds 5
"""
import argparse, glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # repo root (ca_ctns package)
sys.path.insert(0, HERE)                     # scripts/ (run_real_backblaze)
from run_real_backblaze import load_backblaze, DEFAULT_SMART, _find_csvs
from ca_ctns.synthetic import train_val_test_split
from ca_ctns.metrics import evaluate, stratified_concordance
from ca_ctns.models import CA_CTNS
from ca_ctns.train import train_model, predict_survival


def ode_curves(data, splits, seed):
    """ODE-Hazard (SODEN-style: GRU encoder + nonlinear continuous-time hazard),
    trained on the IDENTICAL split so its per-seed scores pair with RSF/DeepHit."""
    model = CA_CTNS(in_ch=data["control"].shape[2], hidden=32,
                    encoder="gru", hazard="nonlinear", informative=False)
    model, _ = train_model(model, splits, data["t"], epochs=120, cal_w=0.0, seed=seed)
    return predict_survival(model, splits["test"], data["t"])


def _paired_test(diffs):
    """Paired t-test + Wilcoxon on per-seed differences; 95% CI of the mean diff."""
    import numpy as np
    d = np.asarray([x for x in diffs if not np.isnan(x)], float)
    n = len(d)
    out = {"n": n, "mean_diff": float(np.mean(d)) if n else float("nan"),
           "wins": int(np.sum(d > 0))}
    if n >= 2:
        sd = float(np.std(d, ddof=1)); se = sd / np.sqrt(n)
        out["ci95"] = [out["mean_diff"] - 1.96 * se, out["mean_diff"] + 1.96 * se]
        try:
            from scipy.stats import ttest_rel, wilcoxon
            out["t_p"] = float(ttest_rel(d, np.zeros_like(d)).pvalue)
            if np.any(d != 0):
                out["wilcoxon_p"] = float(wilcoxon(d).pvalue)
        except Exception:
            # normal-approx t fallback if scipy missing
            import math
            tstat = out["mean_diff"] / (se + 1e-12)
            out["t_p"] = float(math.erfc(abs(tstat) / math.sqrt(2)))
    return out


def _flat(split):
    """Flatten standardized within-window SMART channels to a tabular feature vector."""
    tl = split["telem"]
    return tl.reshape(tl.shape[0], -1).astype("float32")


def rsf_curves(Xtr, ytr, dtr, Xte, t_grid, seed):
    from sksurv.ensemble import RandomSurvivalForest
    from sksurv.util import Surv
    y = Surv.from_arrays(event=dtr.astype(bool), time=ytr)
    rsf = RandomSurvivalForest(n_estimators=200, min_samples_leaf=15,
                               max_features="sqrt", n_jobs=-1, random_state=seed).fit(Xtr, y)
    # scikit-survival renamed event_times_ -> unique_times_ (>=0.22)
    times = getattr(rsf, "unique_times_", None)
    if times is None:
        times = rsf.event_times_
    Sarr = rsf.predict_survival_function(Xte, return_array=True)   # [n, len(times)]
    return np.vstack([np.interp(t_grid, times, Sarr[i], left=1.0, right=Sarr[i][-1])
                      for i in range(Sarr.shape[0])])


def deephit_curves(Xtr, ytr, dtr, Xva, yva, dva, Xte, t_grid, seed):
    import torch, torchtuples as tt
    from pycox.models import DeepHitSingle
    torch.manual_seed(seed)
    nd = 20
    lab = DeepHitSingle.label_transform(nd)
    ytr_t = lab.fit_transform(ytr.astype("float32"), dtr.astype("float32"))
    yva_t = lab.transform(yva.astype("float32"), dva.astype("float32"))
    net = tt.practical.MLPVanilla(Xtr.shape[1], [64, 64], lab.out_features,
                                  batch_norm=True, dropout=0.1)
    model = DeepHitSingle(net, tt.optim.Adam, alpha=0.2, sigma=0.1, duration_index=lab.cuts)
    model.optimizer.set_lr(1e-3)
    model.fit(Xtr, ytr_t, batch_size=256, epochs=100, val_data=(Xva, yva_t),
              callbacks=[tt.callbacks.EarlyStopping(patience=10)], verbose=False)
    surv = model.predict_surv_df(Xte)          # index=cuts, columns=samples
    cuts = surv.index.values.astype("float32")
    return np.vstack([np.interp(t_grid, cuts, surv.iloc[:, i].values, left=1.0,
                                right=surv.iloc[:, i].values[-1]) for i in range(Xte.shape[0])])


def deepsurv_curves(Xtr, ytr, dtr, Xva, yva, dva, Xte, t_grid, seed):
    """DeepSurv (pycox CoxPH): a CONTINUOUS neural model on the SAME flattened
    features as RSF/DeepHit. Isolates representation (flat vs trajectory) from
    architecture when read against ODE-Hazard (neural on the raw trajectory)."""
    import torch, torchtuples as tt
    from pycox.models import CoxPH
    torch.manual_seed(seed)
    net = tt.practical.MLPVanilla(Xtr.shape[1], [64, 64], 1, batch_norm=True,
                                  dropout=0.1, output_bias=False)
    model = CoxPH(net, tt.optim.Adam)
    model.optimizer.set_lr(1e-3)
    model.fit(Xtr, (ytr.astype("float32"), dtr.astype("float32")), batch_size=256,
              epochs=100, val_data=(Xva, (yva.astype("float32"), dva.astype("float32"))),
              callbacks=[tt.callbacks.EarlyStopping(patience=10)], verbose=False)
    model.compute_baseline_hazards()
    surv = model.predict_surv_df(Xte)
    cuts = surv.index.values.astype("float32")
    return np.vstack([np.interp(t_grid, cuts, surv.iloc[:, i].values, left=1.0,
                                right=surv.iloc[:, i].values[-1]) for i in range(Xte.shape[0])])


def score(name, S, split, t):
    m = evaluate(S, t, split["y"], split["delta"])
    strat = stratified_concordance(S, t, split["y"], split["delta"], split["model_id"])
    m["strat_macro_harrell"] = strat.get("macro_harrell_c", float("nan"))
    print(f"{name:14s} Harrell={m['harrell_c']:.3f} (within {m['strat_macro_harrell']:.3f}) "
          f"Uno={m['uno_c']:.3f} Antolini={m['antolini_c']:.3f} IBS={m['ibs']:.4f}")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/bb_pool")
    ap.add_argument("--models", default="")
    ap.add_argument("--pool_topk", type=int, default=8)
    ap.add_argument("--landmark_days", type=int, default=30)
    ap.add_argument("--max_drives", type=int, default=8000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results_baselines")
    a = ap.parse_args()

    if a.models:
        models = [m.strip() for m in a.models.split(",") if m.strip()]
    elif a.pool_topk:
        import pandas as pd
        tmp = pd.concat([pd.read_csv(f, usecols=lambda c: c in {"model", "failure"})
                         for f in _find_csvs(a.data_dir)], ignore_index=True)
        models = list(tmp.groupby("model")["failure"].sum().sort_values(ascending=False)
                      .index[:a.pool_topk])
    else:
        models = None

    results = {"RSF": [], "DeepHit": [], "DeepSurv-flat": [], "ODE-Hazard": []}
    # per-seed within-model Harrell keyed by seed, for paired tests vs ODE-Hazard
    within = {"RSF": {}, "DeepHit": {}, "DeepSurv-flat": {}, "ODE-Hazard": {}}
    for s in range(a.seeds):
        data = load_backblaze(a.data_dir, models, DEFAULT_SMART, a.max_drives, 25, s, a.landmark_days)
        sp = train_val_test_split(data, seed=s)
        Xtr, Xva, Xte = _flat(sp["train"]), _flat(sp["val"]), _flat(sp["test"])
        t = data["t"]
        print(f"\n--- seed {s} ---")
        # ODE-Hazard neural reference on the SAME split (paired comparator)
        try:
            S = ode_curves(data, sp, s)
            m = score("ODE-Hazard", S, sp["test"], t)
            results["ODE-Hazard"].append(m); within["ODE-Hazard"][s] = m["strat_macro_harrell"]
        except Exception as e:
            print(f"ODE-Hazard failed: {e}")
        try:
            S = rsf_curves(Xtr, sp["train"]["y"], sp["train"]["delta"], Xte, t, s)
            m = score("RSF", S, sp["test"], t)
            results["RSF"].append(m); within["RSF"][s] = m["strat_macro_harrell"]
        except ImportError:
            print("RSF skipped: pip install scikit-survival")
        except Exception as e:
            print(f"RSF failed: {e}")
        try:
            S = deephit_curves(Xtr, sp["train"]["y"], sp["train"]["delta"],
                               Xva, sp["val"]["y"], sp["val"]["delta"], Xte, t, s)
            m = score("DeepHit", S, sp["test"], t)
            results["DeepHit"].append(m); within["DeepHit"][s] = m["strat_macro_harrell"]
        except ImportError:
            print("DeepHit skipped: pip install pycox torchtuples")
        except Exception as e:
            print(f"DeepHit failed: {e}")
        try:
            S = deepsurv_curves(Xtr, sp["train"]["y"], sp["train"]["delta"],
                                Xva, sp["val"]["y"], sp["val"]["delta"], Xte, t, s)
            m = score("DeepSurv-flat", S, sp["test"], t)
            results["DeepSurv-flat"].append(m); within["DeepSurv-flat"][s] = m["strat_macro_harrell"]
        except ImportError:
            print("DeepSurv skipped: pip install pycox torchtuples")
        except Exception as e:
            print(f"DeepSurv failed: {e}")

    print("\n=== multi-seed means ===")
    summary = {}
    for name, runs in results.items():
        if not runs:
            continue
        agg = {}
        for k in ["harrell_c", "strat_macro_harrell", "uno_c", "antolini_c", "ibs"]:
            v = [r[k] for r in runs if k in r and not (isinstance(r[k], float) and np.isnan(r[k]))]
            agg[k] = [float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0)]
        summary[name] = agg
        print(f"{name:10s} Harrell {agg['harrell_c'][0]:.3f}±{agg['harrell_c'][1]:.3f}  "
              f"within {agg['strat_macro_harrell'][0]:.3f}±{agg['strat_macro_harrell'][1]:.3f}  "
              f"Uno {agg['uno_c'][0]:.3f}  Antolini {agg['antolini_c'][0]:.3f}  IBS {agg['ibs'][0]:.4f}")
    # paired within-model-Harrell tests vs the ODE-Hazard neural reference (same splits)
    paired = {}
    ode = within["ODE-Hazard"]
    if ode:
        print("\n=== paired within-model Harrell vs ODE-Hazard (same splits) ===")
        for name in ("RSF", "DeepHit", "DeepSurv-flat"):
            seeds_common = sorted(set(within[name]) & set(ode))
            if len(seeds_common) < 2:
                continue
            diffs = [within[name][s] - ode[s] for s in seeds_common]
            pt = _paired_test(diffs)
            paired[f"{name}_minus_ODE"] = pt
            ci = pt.get("ci95", [float("nan")] * 2)
            print(f"{name:8s}-ODE  mean_diff={pt['mean_diff']:+.4f}  "
                  f"95%CI[{ci[0]:+.4f},{ci[1]:+.4f}]  "
                  f"t_p={pt.get('t_p', float('nan')):.4f}  "
                  f"wilcoxon_p={pt.get('wilcoxon_p', float('nan')):.4f}  "
                  f"wins={pt['wins']}/{pt['n']}")

    out_obj = {"summary": summary, "paired_vs_ode": paired,
               "per_seed_within_harrell": within, "seeds": a.seeds}
    os.makedirs(a.out, exist_ok=True)
    json.dump(out_obj, open(os.path.join(a.out, "baselines.json"), "w"), indent=2)
    print(f"\nWrote {a.out}/baselines.json (summary + paired tests + per-seed within-model C)")


if __name__ == "__main__":
    main()
