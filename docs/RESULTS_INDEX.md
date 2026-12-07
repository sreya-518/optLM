# Results and evidence index

This index brings the workstreams together without pooling experiments that use
different protocols. Result documents, pilot sections, scripts, raw measurement logs, summaries and
failed attempts are preserved. Four-factor exports are grouped by person under
`ablations/logs/`.

| Experiment | Results and evidence |
| --- | --- |
| Continuous batching and Hugging Face baseline | [Results](../contbatching/RESULTS.md), [runner and protocol](../contbatching/README.md), tracked `contbatching/results*` trees and figures |
| PagedAttention r7 | [Results](../pagedattention/RESULTS.md), [r7a summary](../pagedattention/summaries/r7a_summary.txt), [r7c summary](../pagedattention/summaries/r7c_summary.txt); earlier r5/r6 and Qwen pilot results remain in the same result document |
| Prefix caching | [Results](../prefixcaching/RESULTS.md), [validation](../prefixcaching/VALIDATION.md); three verified repeats, 60 trials / 60,060 requests; original raw archives remain local and ignored |
| Raghav's four-factor share, CPKS 1000–1011 | [Results](../ablations/logs/raghav/README.md), [120 full trials and all attempts](../ablations/logs/raghav/full/), [report](../ablations/logs/raghav/report/summary.md), [verification](../ablations/logs/raghav/verification.json) |
| Mikul's four-factor share, CPKS 0100–0111 | [Results](../ablations/logs/mikul/README.md), [120 full trials and all attempts](../ablations/logs/mikul/full/), [report](../ablations/logs/mikul/report/summary.md), [verification](../ablations/logs/mikul/verification.json) |
| CPKS 1100–1111 | [Results](../speculativedecoding/RESULTS.md), [120 full trials](../ablations/logs/joshita/full/), [report](../ablations/logs/joshita/report/summary.md) |
| Sreya's CPKS 0000–0011, all three repeats | [120 full trials](../ablations/logs/sreya/full/); repeat-2 provenance and pilots remain at [ablations/logs/sreya/repeat2-provenance](../ablations/logs/sreya/repeat2-provenance/) |
| Speculative decoding sd-r2/sd-r3 | [Results](../speculativedecoding/RESULTS.md), [sd-r2 logs](../speculativedecoding/logs/sd-r2/), [sd-r3 logs](../speculativedecoding/logs/sd-r3/) |
| A100 vLLM, CPKS 1111 | [30 valid full trials](../speculativedecoding/logs/a100/full/), [runner](../speculativedecoding/a100/run_a100.py), pilots and environment files in `speculativedecoding/logs/a100/` |
| A100 SGLang, CPKS 1111 | [30 valid full trials](../speculativedecoding/logs/a100-sglang/full/), [runner](../speculativedecoding/a100/run_a100_sglang.py), pilots and separately labeled client/server environment files in `speculativedecoding/logs/a100-sglang/` |
| L4 SGLang versus L4 vLLM, CPKS 1111 | [Comparison and caveats](../speculativedecoding/logs/l4-sglang/README.md), [runner](../speculativedecoding/l4/run_l4_sglang.py), [all full attempts](../speculativedecoding/logs/l4-sglang/full/) |

The L4 SGLang set contains **27 valid cells out of 30**. Chat rate 8 ran out of
GPU memory in all three repeats; all eight failed attempts are preserved. These
are recorded experimental failures, not successful measurements or missing files
to silently fill. The matched L4 vLLM baseline is `ablations/logs/joshita/full/1111`.

The committed full four-factor exports cover all 480 unique cells: 120 each for
CPKS 0000–0011, 0100–0111, 1000–1011 and 1100–1111. The PagedAttention r7 results
use a different protocol and are not part of the four-factor grid.

Capacity definitions, sample sizes, memory budgets and TPOT definitions differ
between some workstreams. Use the source document's methodology when comparing
numbers. In particular, the A100 experiments use their recorded A100 memory
settings rather than assuming the L4's fixed KV allocation. The strict team
report rejects mixed protocol identities; this integration does not override it.
