#!/usr/bin/env python3
"""Phase 4 decider: does the shared-state dependent-censoring head actually help,
and does its benefit GROW with censoring dependence?

For each dependence level d we generate dependent-censored synthetic data
(informative=True, dependence=d) and train the SAME continuous-time model (NCDE +
nonlinear hazard + calibration) with the censoring head ON vs OFF, averaged over
seeds. We report the ON-minus-OFF gaps. The head is a genuine contribution only if,
as d rises, it IMPROVES calibration (IBS gap more negative, D-cal gap more positive)
and/or discrimination (Harrell gap more positive).

  python scripts/run_dependence_sweep.py --deps 0,0.5,1.0,1.5 --seeds 5
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ca_ctns.synthetic import make_synthetic, train_val_test_split
from ca_ctns.models import CA_CTNS
from ca_ctns.train import train_model, predict_survival
from ca_ctns.metrics import evaluate


def run_one(data, informative, epochs, seed):
    t = data["t"]
    splits = train_val_test_split(data, seed=seed)
    model = CA_CTNS(in_ch=data["control"].shape[2], hidden=32, encoder="ncde",
                    hazard="nonlinear", informative=informative)
    model, _ = train_model(model, splits, t, epochs=epochs, cal_w=0.3, seed=seed)
    S = predict_survival(model, splits["test"], t)
    return evaluate(S, t, splits["test"]["y"], splits["test"]["delta"],
                    splits["test"].get("S_true"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deps", default="0,0.5,1.0,1.5")
    ap.add_argument("--scenario", default="S2")
    ap.add_argument("--censoring", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results_dependence")
    args = ap.parse_args()
    deps = [float(x) for x in args.deps.split(",")]
    keys = ["harrell_c", "uno_c", "ibs", "dcal_p"]

    rows = []
    print(f"Dependence sweep | scenario {args.scenario} | target censoring {args.censoring} "
          f"| {args.seeds} seeds\n")
    for d in deps:
        agg = {"on": [], "off": []}
        cens = []
        for s in range(args.seeds):
            data = make_synthetic(n=args.n, scenario=args.scenario, censoring=args.censoring,
                                  informative=True, dependence=d, seed=s)
            cens.append(data["achieved_censoring"])
            agg["on"].append(run_one(data, True, args.epochs, s))
            agg["off"].append(run_one(data, False, args.epochs, s))

        def mean(key, which):
            vals = [m[key] for m in agg[which]
                    if key in m and not (isinstance(m[key], float) and np.isnan(m[key]))]
            return float(np.mean(vals)) if vals else float("nan")

        row = {"dependence": d, "achieved_censoring": float(np.mean(cens))}
        for k in keys:
            row[f"on_{k}"] = mean(k, "on")
            row[f"off_{k}"] = mean(k, "off")
            row[f"gap_{k}"] = row[f"on_{k}"] - row[f"off_{k}"]
        rows.append(row)
        print(f"dep={d:<4} cens~{row['achieved_censoring']:.2f} | "
              f"IBS on {row['on_ibs']:.4f} off {row['off_ibs']:.4f} gap {row['gap_ibs']:+.4f} | "
              f"D-cal on {row['on_dcal_p']:.3f} off {row['off_dcal_p']:.3f} | "
              f"Harrell on {row['on_harrell_c']:.3f} off {row['off_harrell_c']:.3f} gap {row['gap_harrell_c']:+.3f}")

    os.makedirs(args.out, exist_ok=True)
    json.dump(rows, open(os.path.join(args.out, "sweep.json"), "w"), indent=2)
    print("\nDECIDER: the dependent-censoring head is a real contribution if, as dependence")
    print("rises, gap_ibs grows MORE NEGATIVE (lower IBS=better) and/or gap_harrell/D-cal grows")
    print("MORE POSITIVE. A flat or wrong-signed trend means the head does not help.")
    print(f"Wrote {args.out}/sweep.json")


if __name__ == "__main__":
    main()
