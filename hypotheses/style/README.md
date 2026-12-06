# Shared figure style

Every figure is a standalone pgfplots file that `\input`s **`optlm-pgfplots.tex`**, the shared style, so all
graphs use the same fonts, colours and markers:

- workloads: chat = teal, agent = amber (as in the slides)
- GPUs: L4 = slate, A100 = coral; engines: vLLM = solid line with filled marker, SGLang = dashed with open marker
- SLO limits as grey dotted lines; rate sweeps on a log-2 axis with ticks 0.5, 1, 2, 4, 8
- points = median of 3 repeats, error bars = min–max (curves) or SD (bars)

Data tables in `data/` are generated, not edited by hand. To rebuild:

```bash
python3 hypotheses/H4/analyze_h4.py          # trial logs -> H4/figures/data/*.dat, H4/summary.md
bash hypotheses/style/build_figures.sh       # every hypotheses/*/figures/*.tex -> .pdf (brew install tectonic)
```

To add a figure for a hypothesis (e.g. H1): write its table from a script into `hypotheses/H1/figures/data/`,
start the `.tex` in `hypotheses/H1/figures/` with `\documentclass[border=6pt]{standalone}` and
`\input{../../style/optlm-pgfplots.tex}`, and use the `optlm axis` style (plus `rate axis` for rate sweeps).
`build_figures.sh` picks it up automatically. See `hypotheses/H4/figures/` for examples.

**Requirements.** Analysis scripts need only Python 3 (standard library) and the trial logs where they are in Git.
Figures need **tectonic** (`brew install tectonic`; first build downloads LaTeX packages, so it needs internet once)
or **xelatex** run inside the figures folder. Plain `pdflatex` does not work: the style loads its font with
`fontspec`, which needs XeTeX.
