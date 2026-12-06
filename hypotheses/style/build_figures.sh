#!/usr/bin/env bash
# Compile every standalone figure under hypotheses/*/figures/ to PDF with tectonic (brew install tectonic).
# A figure is any .tex there that starts a document (\documentclass); shared bodies like h4_curves.tex are skipped.
#   bash hypotheses/style/build_figures.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for dir in */figures; do
  for tex in "$dir"/*.tex; do
    grep -q '^\\documentclass' "$tex" || continue
    name=$(basename "$tex" .tex)
    (cd "$dir" && tectonic -X compile "$name.tex" >/dev/null 2>"$name.err" || { tail -25 "$name.err"; exit 1; }; rm -f "$name.err")
    echo "built $dir/$name.pdf"
  done
done
