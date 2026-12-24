#!/usr/bin/env bash
# Download whole Backblaze quarters and keep only the 10 needed columns for ALL
# models (streamed from the zip, never stored in full). Deletes each zip after.
#
# Backblaze Drive Stats is public & free under the MIT License (cite Backblaze):
#   https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
#
# Usage:  bash scripts/get_backblaze_multi.sh Q1_2025 Q2_2025
#         (default: Q1_2025 Q2_2025)
set -euo pipefail

OUT="data/bb_all"
mkdir -p "$OUT" data
SMART="smart_5_raw smart_187_raw smart_188_raw smart_197_raw smart_198_raw smart_9_raw"

if [ "$#" -eq 0 ]; then set -- Q1_2025 Q2_2025; fi

for QY in "$@"; do
  q="${QY%%_*}"; year="${QY##*_}"
  url="https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_${q}_${year}.zip"
  zip="data/${q}_${year}.zip"
  out="$OUT/${q}_${year}.csv"
  echo ">> Downloading $url"
  curl -fL --retry 3 -o "$zip" "$url"
  echo ">> Extracting all models (10 cols) -> $out"
  unzip -p "$zip" '*.csv' | awk -F, -v smart="$SMART" -v out="$out" '
    BEGIN { n = split("date serial_number model failure " smart, want, " "); hdr=0 }
    {
      if ($1 == "date") {                 # a header line (appears once per daily CSV)
        delete col
        for (i = 1; i <= NF; i++) col[$i] = i
        for (k = 1; k <= n; k++) idx[k] = col[want[k]]
        if (!hdr) { line = want[1]; for (k = 2; k <= n; k++) line = line "," want[k]; print line > out; hdr = 1 }
        next
      }
      line = $(idx[1]); for (k = 2; k <= n; k++) line = line "," $(idx[k]); print line > out
    }'
  rm -f "$zip"
  echo "   done: $(wc -l < "$out") rows"
done

echo
echo "Next:"
echo "  python scripts/preprocess_pool.py --data_dir $OUT --out data/bb_pool --topk 8"
