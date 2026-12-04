#!/usr/bin/env bash
# Copy the A100 SGLang results (CPKS 1111, SGLang 0.5.21 on one A100 40 GB, spot) into speculativedecoding/logs/a100-sglang/ so they
# can be committed, then scan the copy for prompt text and secrets. server-environment.txt (the client venv) is saved as client-environment.txt;
# sglang-environment.txt holds SGLang's versions and server_args. trial.json holds timing and token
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
cp "$SRC/plan_a100_sglang.log" "$SRC/plan_a100_sglang_pilot.log" "$SRC/gpu.txt" "$DST/"
# gcp.sh pull fetches ~/sd-venv's pip freeze as server-environment.txt: that is the benchmark client's environment
# (and vLLM's), not SGLang's (~/sgl-venv). Keep it under an honest name and write the SGLang server's versions and
# settings, taken from a finished trial, to sglang-environment.txt.
cp "$SRC/server-environment.txt" "$DST/client-environment.txt"
T=$(dirname "$(find "$DST/full" -name trial.json | sort | head -1)")
python3 - "$T" > "$DST/sglang-environment.txt" <<'PY'
import json, sys, pathlib
t = pathlib.Path(sys.argv[1]); env = json.loads((t / "protocol.json").read_text())["protocol"]["environment"]
print("# SGLang server environment for the A100 SGLang run (from a trial's protocol.json and server.log).")
print("# The full pip freeze of ~/sgl-venv was not saved before the VM was deleted.")
print("# client-environment.txt is the benchmark client's venv (~/sd-venv), not SGLang's.")
print(f"sglang=={env['sglang']}\ntorch=={env['sglang_torch']}\ngpu: {env['gpu']}\npython: {env['python']}")
for line in (t / "server.log").read_text().splitlines():
    if "Attention backend" in line or "server_args=" in line: print(line.split("] ", 1)[-1])
PY

if ! python3 speculativedecoding/scan_logs.py "$DST" "$SRC"; then
  echo "leak scan failed; deleting $DST" >&2
  rm -rf "$DST"
  exit 1
fi
du -sh "$DST"
