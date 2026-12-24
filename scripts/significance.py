#!/usr/bin/env python3
"""Paired across-seed significance for CA-CTNS vs each baseline.

Reads one metrics.json per seed (same pooled dataset, different --seed), and for
Harrell's / Uno's / Antolini's C and the macro WITHIN-MODEL Harrell's C reports the
mean gap (CA-CTNS minus baseline), a 95% CI, paired t-test and Wilcoxon p-values,
and the per-seed win count. Because seeds share the train/val/test construction,
the comparison is paired, which is the right test for "is the gain real?".

  python scripts/significance.py --glob "results_backblaze/pool_seed*/metrics.json"
"""
import argparse, glob, json, sys
import numpy as np

try:
    from scipy import stats as st
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

CA = "CA-CTNS (full)"
METRICS = [("harrell_c", "Harrell-C"),
           ("uno_c", "Uno-C"),
           ("antolini_c", "Antolini-C"),
           ("strat_macro_harrell", "within-model Harrell-C")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="results_backblaze/pool_seed*/metrics.json")
    args = ap.parse_args()
    paths = sorted(glob.glob(args.glob))
    if len(paths) < 2:
        sys.exit(f"Need >=2 seed files; found {len(paths)} for {args.glob}")
    runs = [json.load(open(p))["results"] for p in paths]
    methods = [m for m in runs[0].keys() if m != CA]
    if not HAVE_SCIPY:
        print("(scipy not found: showing gaps/CIs and win counts only; "
              "pip install scipy for p-values)\n")
    print(f"{len(paths)} seeds | paired CA-CTNS vs baselines\n")

    for key, label in METRICS:
        ca = np.array([r.get(CA, {}).get(key, np.nan) for r in runs], float)
        if np.isnan(ca).all():
            print(f"== {label} ==  (not present in these runs)\n"); continue
        print(f"== {label} ==  CA-CTNS {np.nanmean(ca):.3f} \u00b1 {np.nanstd(ca, ddof=1):.3f}")
        for base in methods:
            b = np.array([r.get(base, {}).get(key, np.nan) for r in runs], float)
            mask = ~(np.isnan(ca) | np.isnan(b))
            if mask.sum() < 2:
                continue
            diff = ca[mask] - b[mask]
            md, sd = diff.mean(), diff.std(ddof=1)
            se = sd / np.sqrt(len(diff)); ci = 1.96 * se
            line = (f"   vs {base:34s} gap {md:+.3f}  "
                    f"95% CI [{md - ci:+.3f}, {md + ci:+.3f}]  wins {int((diff > 0).sum())}/{len(diff)}")
            if HAVE_SCIPY and sd > 0:
                tp = st.ttest_rel(ca[mask], b[mask]).pvalue
                try:
                    wp = st.wilcoxon(diff).pvalue
                except Exception:
                    wp = float("nan")
                sig = "  **SIG**" if tp < 0.05 else ""
                line += f"  t-p={tp:.3f}  wilcoxon-p={wp:.3f}{sig}"
            print(line)
        print()


if __name__ == "__main__":
    main()
