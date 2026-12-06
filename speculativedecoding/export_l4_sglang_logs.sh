#!/usr/bin/env bash
# Copy the L4 SGLang results (CPKS 1111, SGLang 0.5.21 on one L4 24 GB, flex-start) into speculativedecoding/logs/l4-sglang/
# so they can be committed, then scan the copy for prompt text and secrets. Same layout as export_a100_sglang_logs.sh.
# SRC is a local copy of the two VMs' GCS output (runs/sgl-l4 = part 1, runs/sgl-l4b = part 2):
#   SRC/results          gsutil rsync of runs/sgl-l4b/results/sglang-l4 (part 2 started from part 1's results, so this has both)
#   SRC/part{1,2}-*.txt   run.log, server-environment.txt (client venv), sglang-environment.txt (uv freeze), gpu.txt
# If the scan finds anything, the export folder is deleted.
#
#   bash speculativedecoding/export_l4_sglang_logs.sh <SRC>
set -euo pipefail
SRC=$(cd "$1" && pwd)
cd "$(dirname "$0")/.."
DST=speculativedecoding/logs/l4-sglang
mkdir -p "$DST"
cp -R "$SRC/results/full" "$DST/"
cp -R "$SRC/results/pilot-mf0.85/pilot" "$DST/"
cp "$SRC/part1-run.log" "$DST/plan_l4_sglang.log"
cp "$SRC/part2-run.log" "$DST/plan_l4_sglang_part2.log"
cp "$SRC/part1-gpu.txt" "$DST/gpu.txt"
cp "$SRC/part1-server-environment.txt" "$DST/client-environment.txt"
cp "$SRC/part1-sglang-environment.txt" "$DST/sglang-environment.txt"
for f in gpu.txt server-environment.txt sglang-environment.txt; do
  cmp -s "$SRC/part1-$f" "$SRC/part2-$f" || echo "note: $f differs between part 1 and part 2" | tee -a "$DST/env-note.txt"
done

python3 - "$DST" <<'PY'
import json, sys, pathlib
kv = {json.loads(p.read_text()).get("kv_cache_tokens") for p in pathlib.Path(sys.argv[1]).rglob("trial.json")}
print("kv_cache_tokens in all trials:", kv)
sys.exit(0 if kv == {26112} else 1)
PY

if ! python3 speculativedecoding/scan_logs.py "$DST" "$SRC/results"; then
  echo "leak scan failed; deleting $DST" >&2
  rm -rf "$DST"
  exit 1
fi
du -sh "$DST"
