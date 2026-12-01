#!/usr/bin/env bash
# Export the sd-r2 and sd-r3 logs (timing/token data only, no LMSYS or output text) into
# speculativedecoding/logs/ so they can be committed, then scan the export for leaks.
# If the scan finds anything, the export folder is deleted.
#
#   bash speculativedecoding/export_sd_logs.sh
set -euo pipefail
cd "$(dirname "$0")/.."

SRC=speculativedecoding/results
DST=speculativedecoding/logs

for run in sd-r2 sd-r3; do
  if [ -e "$DST/$run" ]; then echo "$DST/$run already exists; remove it first" >&2; exit 1; fi
  python3 speculativedecoding/export_logs.py "$SRC/$run" "$DST/$run"
done

if ! python3 speculativedecoding/scan_logs.py "$DST" "$SRC/sd-r2" "$SRC/sd-r3"; then
  echo "leak scan failed; deleting $DST/sd-r2 and $DST/sd-r3" >&2
  rm -rf "$DST/sd-r2" "$DST/sd-r3"
  exit 1
fi
du -sh "$DST"/*
