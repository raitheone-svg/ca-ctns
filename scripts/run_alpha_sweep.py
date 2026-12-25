#!/usr/bin/env python3
"""Major Comment 3 follow-up: does a tunable event/censoring weight alpha rescue the
shared-state dependent-censoring head?

At a fixed (high) censoring dependence, we train the identical NCDE/nonlinear model
with the censoring head OFF (baseline) and ON at several alpha values (the weight on
the censoring NLL term of Eq. 3), averaged over seeds. The head is an actionable
contribution only if some alpha makes ON beat OFF (lower IBS / higher D-cal /
higher Harrell). A flat or wrong-signed result means the null is robust to weighting.

  python scripts/run_alpha_sweep.py --alphas 0.5,1,2,4 --dependence 1.5 --seeds 5
"""
import argparse, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ca_ctns.synthetic import make_synthetic, train_val_test_split
from ca_ctns.models import CA_CTNS
from ca_ctns.train import train_model, predict_survival
from ca_ctns.metrics import evaluate


def run(data, informative, epochs, seed, cens_weight):
    t = data["t"]
    sp = train_val_test_split(data, seed=seed)
    m = CA_CTNS(in_ch=data["control"].shape[2], hidden=32, encoder="ncde",
                hazard="nonlinear", informative=informative)
    m, _ = train_model(m, sp, t, epochs=epochs, cal_w=0.3, seed=seed, cens_weight=cens_weight)
    S = predict_survival(m, sp["test"], t)
    return evaluate(S, t, sp["test"]["y"], sp["test"]["delta"], sp["test"].get("S_true"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alphas", default="0.5,1,2,4")
    ap.add_argument("--dependence", type=float, default=1.5)
    ap.add_argument("--scenario", default="S2")
    ap.add_argument("--censoring", type=float, default=0.5)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--out", default="results_alpha")
    a = ap.parse_args()
    alphas = [float(x) for x in a.alphas.split(",")]
    keys = ["harrell_c", "uno_c", "ibs", "dcal_p"]

    def mk(seed):
        return make_synthetic(n=a.n, scenario=a.scenario, censoring=a.censoring,
                              informative=True, dependence=a.dependence, seed=seed)

    def agg(runs, k):
        v = [r[k] for r in runs if k in r and not (isinstance(r[k], float) and np.isnan(r[k]))]
        return float(np.mean(v)) if v else float("nan")

    print(f"Alpha sweep | dependence={a.dependence} scenario {a.scenario} | {a.seeds} seeds\n")
    off = [run(mk(s), False, a.epochs, s, 1.0) for s in range(a.seeds)]
    offm = {k: agg(off, k) for k in keys}
    print(f"HEAD OFF         IBS {offm['ibs']:.4f}  D-cal {offm['dcal_p']:.3f}  Harrell {offm['harrell_c']:.3f}")
    rows = [{"alpha": "off", **offm}]
    for al in alphas:
        on = [run(mk(s), True, a.epochs, s, al) for s in range(a.seeds)]
        onm = {k: agg(on, k) for k in keys}
        rows.append({"alpha": al, **onm})
        print(f"HEAD ON  a={al:<4}  IBS {onm['ibs']:.4f}  D-cal {onm['dcal_p']:.3f}  "
              f"Harrell {onm['harrell_c']:.3f}   (vs off: IBS {onm['ibs']-offm['ibs']:+.4f}, "
              f"Harrell {onm['harrell_c']-offm['harrell_c']:+.3f})")

    os.makedirs(a.out, exist_ok=True)
    json.dump(rows, open(os.path.join(a.out, "alpha_sweep.json"), "w"), indent=2)
    print("\nActionable if some alpha makes HEAD ON beat OFF (IBS lower and/or Harrell higher).")
    print("A flat/wrong-signed result across alpha means the null is robust to weighting.")
    print(f"Wrote {a.out}/alpha_sweep.json")


if __name__ == "__main__":
    main()
