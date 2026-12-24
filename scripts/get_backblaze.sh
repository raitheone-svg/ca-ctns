#!/usr/bin/env bash
# Download one quarter of Backblaze Drive Stats (public, MIT License) and keep ONLY
# the rows for one drive model and the columns we use -- so it fits a Codespace
# free tier. The full quarter unzips to ~24 GB; this streams each CSV out of the
# zip, filters to the model + 10 columns, and never writes the full extract.
# Cite Backblaze: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
#
# Usage:
#   bash scripts/get_backblaze.sh [QUARTER] [YEAR] [MODEL]
#   bash scripts/get_backblaze.sh Q1 2025 ST16000NM001G     # default
# Output: data/backblaze/bb_<MODEL>_<Q>_<Y>.csv  (small; tens of MB)
# Peak disk during the run ~= the zip (~1 GB), deleted at the end.
set -euo pipefail

Q="${1:-Q1}"; Y="${2:-2025}"; MODEL="${3:-ST16000NM001G}"
BASE="https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"
URL="${BASE}/data_${Q}_${Y}.zip"
COLS="date,serial_number,model,failure,smart_5_raw,smart_187_raw,smart_188_raw,smart_197_raw,smart_198_raw,smart_9_raw"

mkdir -p data/backblaze
cd data/backblaze
zip="data_${Q}_${Y}.zip"
out="bb_${MODEL}_${Q}_${Y}.csv"

echo ">> Downloading ${URL}"
curl -fL --retry 3 -o "$zip" "$URL"

echo ">> Streaming + filtering to model=${MODEL} (10 columns)"
# unzip -p streams all CSV members to stdout (never extracting the 24 GB).
# awk: capture column indices from the first header, skip later headers,
#      keep rows whose model column matches, output only the wanted columns.
unzip -p "$zip" '*.csv' | awk -F, -v m="$MODEL" -v cols="$COLS" '
  BEGIN { n = split(cols, want, ",") }
  $1 == "date" {
    if (hdr) next
    for (i = 1; i <= NF; i++) pos[$i] = i
    line = ""
    for (j = 1; j <= n; j++) line = line (j > 1 ? "," : "") want[j]
    print line; hdr = 1; mcol = pos["model"]; next
  }
  $mcol == m {
    line = ""
    for (j = 1; j <= n; j++) {
      p = pos[want[j]]; v = (p == "" ? "" : $p)
      line = line (j > 1 ? "," : "") v
    }
    print line
  }
' > "$out"

rows=$(($(wc -l < "$out") - 1))
echo ">> Deleting the zip to save space"
rm -f "$zip"
echo ">> Done. ${rows} rows for ${MODEL} in data/backblaze/${out}"
if [ "$rows" -lt 1000 ]; then
  echo ">> NOTE: few rows -- is '${MODEL}' present this quarter? Try another model"
  echo ">>       or quarter; run_real_backblaze.py lists common models if none match."
fi
