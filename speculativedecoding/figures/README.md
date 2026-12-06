# Figures

Every figure is a standalone pgfplots file that `\input`s **`optlm-pgfplots.tex`**, the shared style, so all
graphs use the same fonts, colours and markers:

- workloads: chat = teal, agent = amber (as in the slides)
- GPUs: L4 = slate, A100 = coral; engines: vLLM = solid line with filled marker, SGLang = dashed with open marker
- SLO limits as grey dotted lines; rate sweeps on a log-2 axis with ticks 0.5, 1, 2, 4, 8
- points = median of 3 repeats, error bars = min–max (curves) or SD (bars)

Data tables in `data/` are generated, not edited by hand. To rebuild:

```bash
python3 speculativedecoding/h4/analyze_h4.py          # trial logs -> data/h4_*.dat, h4/summary.md
bash speculativedecoding/figures/build_figures.sh     # .tex -> .pdf (needs tectonic: brew install tectonic)
```

| File | Shows |
|---|---|
| `h4_cost.pdf` | $ per million output tokens at capacity, 4 setups x chat/agent |
| `h4_tpot.pdf` | p99 time per output token vs. arrival rate, with the 100 ms SLO |
| `h4_ttft.pdf` | p99 time to first token vs. arrival rate, with the 2 s SLO |
| `h4_tok.pdf` | output throughput vs. arrival rate |

To add a figure (e.g. for the ablation): write the table from a script into `data/`, start the `.tex` with
`\documentclass[border=6pt]{standalone}` and `\input{optlm-pgfplots.tex}`, use the `optlm axis` style (and
`rate axis` for rate sweeps), and add the file name to `build_figures.sh`.
