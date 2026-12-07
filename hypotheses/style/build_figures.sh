#!/usr/bin/env bash
# Compile every standalone figure under hypotheses/*/figures/ and ablations/figures/ to PDF with tectonic (brew install tectonic),
# then write a transparent PNG (no background, 300 dpi) next to each PDF with pdftocairo
# (brew install poppler; skipped with a warning if missing).
# A figure is any .tex there that starts a document (\documentclass); shared bodies like h4_curves.tex are skipped.
#   bash hypotheses/style/build_figures.sh
set -euo pipefail
cd "$(dirname "$0")/.."
png=yes
command -v pdftocairo >/dev/null || { png=; echo "note: pdftocairo not found (brew install poppler), skipping PNGs"; }
for dir in */figures ../ablations/figures; do
  for tex in "$dir"/*.tex; do
    grep -q '^\\documentclass' "$tex" || continue
    name=$(basename "$tex" .tex)
    (cd "$dir" && tectonic -X compile "$name.tex" >/dev/null 2>"$name.err" || { tail -25 "$name.err"; exit 1; }; rm -f "$name.err")
    if [ -n "$png" ]; then
      pdftocairo -png -transp -r 300 -singlefile "$dir/$name.pdf" "$dir/$name"
      echo "built $dir/$name.pdf, $dir/$name.png"
    else
      echo "built $dir/$name.pdf"
    fi
  done
done
