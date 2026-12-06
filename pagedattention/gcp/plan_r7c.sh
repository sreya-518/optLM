# r7c (chat): rerun after the proposal feedback. Prefix caching on for every config; each rate
# runs 3 times on different windows of the bundle and the call uses the pooled p99 with a
# bootstrap CI; overloaded trials are cut off 120 s after the last arrival and count as failures.
# Paged uses the team grid (0.5-8). Static adds low rates because it already fails at 0.5.
COMMON="--gpu L4 --model $MODEL --max-model-len 8192"
G="--kv-tokens 26112 --arrivals data/arrivals.json --prefix-caching --repeats 3 --trial-seconds 120 --deadline-extra 120"
python experiments.py trace-stats $COMMON
push_results
python experiments.py paged-vs-static $COMMON $G --workload chat --configs paged --n 100 --rates 0.5 1 2 4 6 8 --stop-after-fails 6
push_results
python experiments.py paged-vs-static $COMMON $G --workload chat --configs static-emulated --n 40 --rates 0.0625 0.125 0.25 0.5 1 2 4 6 8 --stop-after-fails 2
push_results
