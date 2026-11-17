# sd-r1 plan (sourced by startup.sh on the VM, inside /opt/sd_bench).
# First speculative-decoding run: n-gram speculation vs. none, 1 repeat, ~2 h of the 3 h cap.
# Same setup as the team: Llama 3.1 8B, 8192 context, KV fixed at 26,112 tokens
# (--kv-cache-memory-bytes 3422552064), shared-v1 traffic on its frozen arrivals, SLO p99 TTFT <= 2 s, p99 TPOT <= 100 ms.
# Order = cheapest, most important first, results pushed after each step.
COMMON="--gpu L4 --model $MODEL --max-model-len 8192 --arrivals data/arrivals.json --trial-seconds 120"

# 1. Does the 1B draft fit next to the 8B model? (records yes/no + KV tokens left; evidence for H3)
python experiments_sd.py draft-fit $COMMON --configs draft1b
push_results

# 2. Greedy-match check: spec decoding must not change outputs at temperature 0.
python experiments_sd.py greedy-match $COMMON --configs ngram --n 50
push_results

# 3. Chat: rate grid for none vs ngram (Mikul's paged chat capacity was 4 req/s).
python experiments_sd.py sweep $COMMON --workload chat --configs none ngram --n 60 --rates 0.5 1 2 4 6
push_results

# 4. Agent: lower grid (Mikul's agent capacity was ~0.19 sessions/s, TPOT-limited).
python experiments_sd.py sweep $COMMON --workload agent --configs none ngram --n 30 --rates 0.0625 0.125 0.25 0.5
push_results
