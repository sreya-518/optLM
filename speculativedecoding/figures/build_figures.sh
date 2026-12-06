#!/usr/bin/env bash
# Compile every standalone figure in this folder to PDF with tectonic (brew install tectonic).
#   bash speculativedecoding/figures/build_figures.sh
set -euo pipefail
cd "$(dirname "$0")"
for f in h4_tpot h4_ttft h4_tok h4_cost; do tectonic -X compile "$f.tex" >/dev/null 2>"$f.err" || { tail -25 "$f.err"; exit 1; }; rm -f "$f.err" && echo "built $f.pdf"; done
