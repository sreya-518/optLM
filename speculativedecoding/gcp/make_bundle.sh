#!/bin/bash
# Build the code+data bundle for one run and upload it, so the waiting VM can start.
# Contents: experiments_sd.py, client.py/server.py/experiments.py (unchanged copies of Mikul's),
# shared-v1 chat.jsonl/agent.jsonl/arrivals.json, and the chosen plan as plan.sh.
#   bash speculativedecoding/gcp/make_bundle.sh sd-r1 speculativedecoding/gcp/plan_ngram.sh
#   UPLOAD=0 bash ... builds it locally only
set -eu
BUCKET=coms4995-jg5150-runs
RUN=${1:?usage: make_bundle.sh RUN_ID PLAN}
PLAN=${2:?usage: make_bundle.sh RUN_ID PLAN}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
BUILD=$ROOT/speculativedecoding/build
rm -rf "$BUILD/sd_bench" && mkdir -p "$BUILD/sd_bench/data"
cp "$ROOT"/speculativedecoding/{experiments_sd.py,client.py,server.py,experiments.py} "$BUILD/sd_bench/"
cp "$ROOT"/traffic/data/shared-v1/{chat.jsonl,agent.jsonl,arrivals.json} "$BUILD/sd_bench/data/"
cp "$PLAN" "$BUILD/sd_bench/plan.sh"
(cd "$BUILD" && tar czf sd_bench.tar.gz sd_bench)
ls -lh "$BUILD/sd_bench.tar.gz"
if [ "${UPLOAD:-1}" = 1 ]; then
  gsutil cp "$BUILD/sd_bench.tar.gz" "gs://$BUCKET/runs/$RUN/"
fi
