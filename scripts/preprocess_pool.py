#!/usr/bin/env python3
"""Extract the top-failure drive models from raw Backblaze CSVs into compact files.

Reads the raw daily CSVs ONCE (two cheap passes) and writes one small per-model
CSV (10 columns) for the K models with the most failures, so the experiment loader
reads a few MB per run instead of the full raw dump.

  python scripts/preprocess_pool.py --data_dir data/backblaze --out data/bb_pool --topk 8
"""
import argparse, glob, os, sys
import pandas as pd

SMART = ["smart_5_raw", "smart_187_raw", "smart_188_raw",
         "smart_197_raw", "smart_198_raw", "smart_9_raw"]
KEEP = ["date", "serial_number", "model", "failure"] + SMART


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/backblaze")
    ap.add_argument("--out", default="data/bb_pool")
    ap.add_argument("--topk", type=int, default=8)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*.csv")))
    if not files:
        sys.exit(f"No CSVs under {args.data_dir}")
    os.makedirs(args.out, exist_ok=True)

    def _safe_read(f, cols):
        try:
            df = pd.read_csv(f, usecols=lambda c: c in cols)
        except Exception as e:
            try:
                df = pd.read_csv(f)
                df = df[[c for c in cols if c in df.columns]]
            except Exception as e2:
                print(f"  SKIP (unreadable): {f} ({e2})", flush=True)
                return None
        if df is None or len(df) == 0 or "model" not in df.columns or "failure" not in df.columns:
            print(f"  SKIP (empty/missing cols): {f}", flush=True)
            return None
        return df

    # Pass 1: count failures per model (read only 2 columns -> fast)
    print(f"Pass 1/2: counting failures across {len(files)} files ...")
    fails = {}
    for i, f in enumerate(files):
        df = _safe_read(f, {"model", "failure"})
        if df is None:
            continue
        for m, c in df.groupby("model")["failure"].sum().items():
            fails[m] = fails.get(m, 0) + int(c)
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)
    if not fails:
        sys.exit("ERROR: no usable CSVs found; nothing counted. Check data_dir / re-download.")
    top = sorted(fails.items(), key=lambda kv: -kv[1])[:args.topk]
    sel = [m for m, _ in top]
    print("Top models by failures:")
    for m, c in top:
        print(f"  {m:22s} {c:>6d} failures")

    # Pass 2: extract the 10 kept columns for the selected models
    print(f"Pass 2/2: extracting {len(sel)} models ...")
    written = {m: False for m in sel}
    for i, f in enumerate(files):
        df = _safe_read(f, set(KEEP))
        if df is None:
            continue
        df = df[df["model"].isin(sel)]
        for m, g in df.groupby("model"):
            p = os.path.join(args.out, f"{m}.csv")
            g.to_csv(p, mode="a", header=not written[m], index=False)
            written[m] = True
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)
    if not any(written.values()):
        sys.exit("ERROR: no rows extracted for the selected models; bb_pool not created.")

    total = 0
    for m in sel:
        p = os.path.join(args.out, f"{m}.csv")
        n = sum(1 for _ in open(p)) - 1
        total += n
        print(f"  wrote {n:>8d} rows -> {p}")
    print(f"Done. {total} rows across {len(sel)} models in {args.out}/")


if __name__ == "__main__":
    main()
