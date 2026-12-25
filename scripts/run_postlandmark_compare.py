#!/usr/bin/env python3
"""Post-landmark hazard formulation: progressive latent state vs frozen z(W).

Reviewer concern: the default readout evaluates the hazard at the within-window state
aligned to each horizon position, z(s) with s=tau/H, so an early future time uses only
an early fraction of the landmark history. The conventional landmark setting conditions
the WHOLE future curve on the complete history, i.e. the final state z(W):

    progressive:  lambda_i(tau) = softplus(g(z_i(tau/H), phi(tau/H)))   [default]
    frozen:       lambda_i(tau) = softplus(g(z_i(W),      phi(tau/H)))   [--freeze]

This script trains each neural design BOTH ways on the IDENTICAL splits/seeds and
reports Harrell, within-model Harrell, Uno, Antolini C and IPCW IBS, plus the paired
(frozen - progressive) difference per model, so the comparison can go into the paper.

  python scripts/run_postlandmark_compare.py --data_dir data/bb_pool --pool_topk 8 --seeds 15
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from run_real_backblaze import load_backblaze, DEFAULT_SMART, _find_csvs
from ca_ctns.config import MODEL_ZOO
from ca_ctns.models import CA_CTNS
from ca_ctns.train import train_model, predict_survival
from ca_ctns.synthetic import train_val_test_split
from ca_ctns.metrics import evaluate, stratified_concordance

METRICS = ["harrell_c", "strat_macro_harrell", "uno_c", "antolini_c", "ibs"]


def _eval_model(spec, data, sp, seed, freeze):
    model = CA_CTNS(in_ch=data["control"].shape[2], hidden=32, encoder=spec["encoder"],
                    hazard=spec["hazard"], informative=spec["informative"],
                    freeze_state=freeze)
    model, _ = train_model(model, sp, data["t"], epochs=120, cal_w=spec["cal_w"], seed=seed)
    S = predict_survival(model, sp["test"], data["t"])
    m = evaluate(S, data["t"], sp["test"]["y"], sp["test"]["delta"])
    strat = stratified_concordance(S, data["t"], sp["test"]["y"], sp["test"]["delta"],
                                   sp["test"]["model_id"])
    m["strat_macro_harrell"] = strat.get("macro_harrell_c", float("nan"))
    return m


def _mean_sd(vals):
    v = [x for x in vals if not (isinstance(x, float) and np.isnan(x))]
    if not v:
        return [float("nan"), float("nan")]
    return [float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0)]


def _paired(a, b):
    """paired t-test + Wilcoxon of (a-b) across seeds; 95% CI of the mean diff."""
    d = np.array([x - y for x, y in zip(a, b) if not (np.isnan(x) or np.isnan(y))], float)
    n = len(d)
    out = {"n": n, "mean_diff": float(np.mean(d)) if n else float("nan")}
    if n >= 2:
        se = float(np.std(d, ddof=1)) / np.sqrt(n)
        out["ci95"] = [out["mean_diff"] - 1.96 * se, out["mean_diff"] + 1.96 * se]
        try:
            from scipy.stats import ttest_rel, wilcoxon
            out["t_p"] = float(ttest_rel(d, np.zeros_like(d)).pvalue)
            if np.any(d != 0):
                out["wilcoxon_p"] = float(wilcoxon(d).pvalue)
        except Exception:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/bb_pool")
    ap.add_argument("--models", default="")
    ap.add_argument("--pool_topk", type=int, default=8)
    ap.add_argument("--landmark_days", type=int, default=30)
    ap.add_argument("--max_drives", type=int, default=8000)
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--standardize_on", choices=["all", "train"], default="all")
    ap.add_argument("--out", default="results_postlandmark")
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

    # per (model, readout) -> list over seeds of metric dicts
    runs = {name: {"progressive": [], "frozen": []} for name in MODEL_ZOO}
    for s in range(a.seeds):
        data = load_backblaze(a.data_dir, models, DEFAULT_SMART, a.max_drives, 25, s,
                              a.landmark_days, standardize_on=a.standardize_on)
        sp = train_val_test_split(data, seed=s)
        print(f"\n--- seed {s} ---")
        for name, spec in MODEL_ZOO.items():
            for readout, frz in (("progressive", False), ("frozen", True)):
                m = _eval_model(spec, data, sp, s, frz)
                runs[name][readout].append(m)
                print(f"{name:34s} [{readout:11s}] "
                      f"H={m['harrell_c']:.3f} within={m['strat_macro_harrell']:.3f} "
                      f"Uno={m['uno_c']:.3f} Ant={m['antolini_c']:.3f} IBS={m['ibs']:.4f}")

    print("\n=== means (mean +/- sd over seeds) and frozen-minus-progressive paired tests ===")
    summary = {}
    for name in MODEL_ZOO:
        entry = {"progressive": {}, "frozen": {}, "paired_frozen_minus_prog": {}}
        for readout in ("progressive", "frozen"):
            for k in METRICS:
                entry[readout][k] = _mean_sd([r[k] for r in runs[name][readout]])
        for k in METRICS:
            pa = [r[k] for r in runs[name]["frozen"]]
            pb = [r[k] for r in runs[name]["progressive"]]
            entry["paired_frozen_minus_prog"][k] = _paired(pa, pb)
        summary[name] = entry
        wp = entry["progressive"]["strat_macro_harrell"]
        wf = entry["frozen"]["strat_macro_harrell"]
        pt = entry["paired_frozen_minus_prog"]["strat_macro_harrell"]
        print(f"{name:34s} within-C prog {wp[0]:.3f}±{wp[1]:.3f}  "
              f"frozen {wf[0]:.3f}±{wf[1]:.3f}  "
              f"diff {pt.get('mean_diff', float('nan')):+.4f} "
              f"(t_p={pt.get('t_p', float('nan')):.3f})")

    os.makedirs(a.out, exist_ok=True)
    json.dump({"summary": summary, "seeds": a.seeds, "standardize_on": a.standardize_on},
              open(os.path.join(a.out, "postlandmark.json"), "w"), indent=2)
    print(f"\nWrote {a.out}/postlandmark.json")


if __name__ == "__main__":
    main()
