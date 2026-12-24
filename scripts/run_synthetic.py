#!/usr/bin/env python3
"""Run the synthetic survival benchmark: train every model on each
(scenario x censoring) cell across several seeds, score it, and write results.

Open this file in VS Code and Run (or: python scripts/run_synthetic.py --smoke).

Outputs (under --out, default results/):
  results.json      full nested results
  summary.csv       one row per (scenario, censoring, model): mean +/- std
  summary.md        a Markdown table you can paste into the manuscript
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ca_ctns.synthetic import make_synthetic, train_val_test_split
from ca_ctns.models import CA_CTNS
from ca_ctns.train import train_model, predict_survival
from ca_ctns.metrics import evaluate
from ca_ctns.conformal import conformal_lower_bound
from ca_ctns.config import MODEL_ZOO, ABLATIONS


def run_cell(spec, scenario, censoring, informative_data, n, L, seed, epochs):
    data = make_synthetic(n=n, scenario=scenario, censoring=censoring,
                          informative=informative_data, L=L, seed=seed)
    splits = train_val_test_split(data, seed=seed)
    model = CA_CTNS(in_ch=data["control"].shape[2], hidden=24,
                    encoder=spec["encoder"], hazard=spec["hazard"],
                    informative=spec["informative"])
    model, _ = train_model(model, splits, data["t"], epochs=epochs,
                           cal_w=spec["cal_w"], seed=seed)
    S_test = predict_survival(model, splits["test"], data["t"])
    m = evaluate(S_test, data["t"], splits["test"]["y"], splits["test"]["delta"],
                 S_true=splits["test"]["S_true"])
    S_cal = predict_survival(model, splits["val"], data["t"])
    conf = conformal_lower_bound(S_cal, splits["val"], S_test, splits["test"], data["t"], alpha=0.1)
    m["cov@90"] = conf["coverage"]
    m["achieved_censoring"] = data["achieved_censoring"]
    return m


def aggregate(vals):
    arr = np.array([v for v in vals if v == v])   # drop NaN
    if len(arr) == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny fast run to validate the pipeline")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ablations", action="store_true", help="also run the ablation zoo")
    ap.add_argument("--informative-data", action="store_true", default=True,
                    help="generate dependent (informative) censoring")
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--scenarios", default=None, help="comma list, e.g. S1,S2,S3")
    ap.add_argument("--cens", default=None, help="comma list, e.g. 0.2,0.4,0.6")
    args = ap.parse_args()

    if args.smoke:
        scenarios, cens, seeds, n, L, epochs = ["S2"], [0.4], [0, 1], 400, 20, 40
    else:
        scenarios, cens, seeds, n, L, epochs = ["S1", "S2", "S3"], [0.2, 0.4, 0.6], [0, 1, 2, 3, 4], 700, 25, 80
    if args.scenarios: scenarios = args.scenarios.split(",")
    if args.cens: cens = [float(x) for x in args.cens.split(",")]
    if args.seeds is not None: seeds = list(range(args.seeds))
    if args.n is not None: n = args.n
    if args.epochs is not None: epochs = args.epochs

    zoo = dict(MODEL_ZOO)
    if args.ablations:
        zoo.update(ABLATIONS)

    os.makedirs(args.out, exist_ok=True)
    results, rows = {}, []
    t0 = time.time()
    for sc in scenarios:
        for c in cens:
            cell = f"{sc}_cens{int(c*100)}"
            results[cell] = {}
            for name, spec in zoo.items():
                per_seed = []
                for sd in seeds:
                    m = run_cell(spec, sc, c, args.informative_data, n, L, sd, epochs)
                    per_seed.append(m)
                agg = {}
                for key in per_seed[0]:
                    mu, sdv = aggregate([p[key] for p in per_seed])
                    agg[key] = {"mean": mu, "std": sdv}
                results[cell][name] = {"per_seed": per_seed, "agg": agg}
                rows.append((sc, c, name, agg))
                print(f"[{time.time()-t0:6.1f}s] {cell:12s} {name:34s} "
                      f"Uno-C={agg['uno_c']['mean']:.3f}  IBS={agg['ibs']['mean']:.3f}  "
                      f"D-cal p={agg['dcal_p']['mean']:.3f}  cov@90={agg['cov@90']['mean']:.3f}")

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # CSV + Markdown summaries
    cols = ["harrell_c", "uno_c", "antolini_c", "ibs", "dcal_p", "cov@90", "surv_rmse"]
    with open(os.path.join(args.out, "summary.csv"), "w") as f:
        f.write("scenario,censoring,model," + ",".join(c + "_mean" for c in cols) + "," +
                ",".join(c + "_std" for c in cols) + "\n")
        for sc, c, name, agg in rows:
            f.write(f"{sc},{c},{name}," +
                    ",".join(f"{agg[k]['mean']:.4f}" for k in cols) + "," +
                    ",".join(f"{agg[k]['std']:.4f}" for k in cols) + "\n")

    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write("| Scenario | Cens. | Model | Harrell C | Uno C | Antolini C | IBS | D-cal p | Cov@90 | Surv RMSE |\n")
        f.write("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n")
        for sc, c, name, agg in rows:
            f.write(f"| {sc} | {int(c*100)}% | {name} | " +
                    " | ".join(f"{agg[k]['mean']:.3f}" for k in cols) + " |\n")
    print(f"\nDone in {time.time()-t0:.1f}s. Wrote results/ -> results.json, summary.csv, summary.md")


if __name__ == "__main__":
    main()
