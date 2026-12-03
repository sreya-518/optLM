#!/usr/bin/env bash
# Copy the four-factor ablation results (CPKS 1100-1111) into speculativedecoding/logs/ablation/ so they
# can be committed, then scan the copy for prompt text and secrets. trial.json holds timing and token
# counts only (no text); server/progress/gate logs are copied as is and covered by the scan.
# If the scan finds anything, the export folder is deleted.
#
#   bash speculativedecoding/export_ablation_logs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=speculativedecoding/results/ablation
DST=speculativedecoding/logs/ablation
if [ -e "$DST" ]; then echo "$DST already exists; remove it first" >&2; exit 1; fi
mkdir -p "$DST"
cp -R "$SRC/full" "$SRC/pilot" "$SRC/report" "$DST/"
cp "$SRC/plan_ablation.log" "$SRC/plan_ablation_pilot.log" "$SRC/gpu.txt" "$SRC/server-environment.txt" "$DST/"

if ! python3 speculativedecoding/scan_logs.py "$DST" "$SRC"; then
  echo "leak scan failed; deleting $DST" >&2
  rm -rf "$DST"
  exit 1
fi
du -sh "$DST"
