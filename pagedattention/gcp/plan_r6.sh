# r6: follow-up to r5. r5 found no agent capacity at 0.5 sessions/s (both configs) and no
# static chat capacity at 0.5 req/s, so search lower rates. Same KV budget as r5 (26112 tokens -> static cap 3).
COMMON="--gpu L4 --model $MODEL --max-model-len 8192"
LOW="--kv-tokens 26112 --arrivals data/arrivals.json --n 30 --trial-seconds 120 --rates 0.0625 0.125 0.25 0.5"
python experiments.py paged-vs-static $COMMON $LOW --workload agent
push_results
python experiments.py paged-vs-static $COMMON $LOW --workload chat --configs static-emulated
push_results
python experiments.py block-size $COMMON $LOW --workload agent
push_results
