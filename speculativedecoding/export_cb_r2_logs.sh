#!/usr/bin/env bash
# Copy repeat 2 of the continuous-batching workstream's ablation share (CPKS 0000/0001/0010/0011, chat/agent x
# rates 0.5-8 = 40 trials, vLLM on a spot L4, run here because that workstream's VM ran repeats 0 and 1) into
# ablations/logs/sreya/repeat2-provenance/ so it can be committed, then scan the copy for prompt text and secrets.
# The full/ trials were later moved to ablations/logs/sreya/full/ (beside repeats 0 and 1); delete
# ablations/logs/sreya/repeat2-provenance/full after re-running this so the team report does not see duplicate trials.
# trial.json holds timing and token counts only (no text); server/progress/gate logs are copied as is and covered
# by the scan. If the scan finds anything, the export folder is deleted.
#
#   bash speculativedecoding/export_cb_r2_logs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=speculativedecoding/results/cb-r2
DST=ablations/logs/sreya/repeat2-provenance
if [ -e "$DST" ]; then echo "$DST already exists; remove it first" >&2; exit 1; fi
mkdir -p "$DST"
cp -R "$SRC/full" "$SRC/pilot" "$DST/"
cp "$SRC/plan_cb_r2.log" "$SRC/plan_cb_r2_pilot.log" "$SRC/gpu.txt" "$SRC/server-environment.txt" "$DST/"

if ! python3 speculativedecoding/scan_logs.py "$DST" "$SRC"; then
  echo "leak scan failed; deleting $DST" >&2
  rm -rf "$DST"
  exit 1
fi
du -sh "$DST"
