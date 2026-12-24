#!/usr/bin/env bash
# Download one quarter of the Backblaze Drive Stats dataset (public, MIT License).
# Source: https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data
# Cite Backblaze if you use this data.
#
# Usage:
#   bash scripts/get_backblaze.sh [QUARTER] [YEAR]
#   bash scripts/get_backblaze.sh Q1 2025        # default
#
# One quarter unzips to several GB of daily CSVs (one row per drive per day,
# with ~130 SMART columns). Make sure you have the disk space (a Codespace has
# ~32 GB). Files land in data/backblaze/ and are flattened so the runner finds
# them with a recursive glob.
set -euo pipefail

Q="${1:-Q1}"
Y="${2:-2025}"
BASE="https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data"
URL="${BASE}/data_${Q}_${Y}.zip"

mkdir -p data/backblaze
cd data/backblaze
echo ">> Downloading ${URL}"
curl -fL --retry 3 -o "data_${Q}_${Y}.zip" "${URL}"
echo ">> Unzipping"
unzip -o -q "data_${Q}_${Y}.zip"
# Flatten: Backblaze zips extract into a dated subfolder; move all CSVs up.
find . -name '*.csv' -exec mv -n {} . \; 2>/dev/null || true
n=$(ls -1 *.csv 2>/dev/null | wc -l | tr -d ' ')
echo ">> Done. ${n} daily CSV files in data/backblaze/"
echo ">> (You can delete data_${Q}_${Y}.zip to save space.)"
