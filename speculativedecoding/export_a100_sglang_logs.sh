#!/usr/bin/env bash
# Copy the A100 SGLang results (CPKS 1111, SGLang 0.5.21 on one A100 40 GB, spot) into speculativedecoding/logs/a100-sglang/ so they
# can be committed, then scan the copy for prompt text and secrets. trial.json holds timing and token
# counts only (no text); server/progress/gate logs are copied as is and covered by the scan.
# If the scan finds anything, the export folder is deleted.
#
#   bash speculativedecoding/export_a100_sglang_logs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=speculativedecoding/results/a100-sglang
DST=speculativedecoding/logs/a100-sglang
if [ -e "$DST" ]; then echo "$DST already exists; remove it first" >&2; exit 1; fi
mkdir -p "$DST"
cp -R "$SRC/full" "$SRC/pilot" "$DST/"
cp "$SRC/plan_a100_sglang.log" "$SRC/plan_a100_sglang_pilot.log" "$SRC/gpu.txt" "$SRC/server-environment.txt" "$DST/"

if ! python3 speculativedecoding/scan_logs.py "$DST" "$SRC"; then
  echo "leak scan failed; deleting $DST" >&2
  rm -rf "$DST"
  exit 1
fi
du -sh "$DST"
