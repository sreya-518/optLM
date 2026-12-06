# r7a (agent): same method as r7c. Agent capacity in r6 was about 0.19 sessions/s for both
# configs, so the grid starts low; it stops after two consecutive failing rates.
COMMON="--gpu L4 --model $MODEL --max-model-len 8192"
G="--kv-tokens 26112 --arrivals data/arrivals.json --prefix-caching --repeats 3 --trial-seconds 120 --deadline-extra 120"
R="0.0625 0.125 0.1875 0.25 0.5 1 2 4 6 8"
python experiments.py paged-vs-static $COMMON $G --workload agent --configs paged --n 30 --rates $R --stop-after-fails 2
push_results
python experiments.py paged-vs-static $COMMON $G --workload agent --configs static-emulated --n 30 --rates $R --stop-after-fails 2
push_results
