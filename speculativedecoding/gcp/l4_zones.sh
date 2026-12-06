#!/usr/bin/env bash
# Read-only: every zone that offers NVIDIA L4, with this project's L4 quota in its region, and
# whether gcp.sh already tries it. Creates nothing. (bash 3.2 compatible: macOS default.)
#   bash speculativedecoding/gcp/l4_zones.sh
set -euo pipefail
P=(--project=coms4995-jg5150)
TRIED="us-east4-a us-east4-c us-west4-a us-west4-c us-central1-a us-central1-b us-central1-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c"
zones=$(gcloud "${P[@]}" compute accelerator-types list --filter="name~^nvidia-l4$" --format='value(zone.basename())' | sort)
printf '%-26s %-10s %s\n' zone "L4 quota" "tried by gcp.sh"
last_region=""; q="?"
for z in $zones; do
  r=${z%-*}
  if [[ "$r" != "$last_region" ]]; then
    q=$(gcloud "${P[@]}" compute regions describe "$r" \
      --format='value(quotas.filter(metric:NVIDIA_L4_GPUS).extract(limit).flatten())' 2>/dev/null || echo "?")
    last_region=$r
  fi
  t=no; [[ " $TRIED " == *" $z "* ]] && t=yes
  printf '%-26s %-10s %s\n' "$z" "${q:-?}" "$t"
done
echo "global GPUS_ALL_REGIONS: $(gcloud "${P[@]}" compute project-info describe --format='value(quotas.filter(metric:GPUS_ALL_REGIONS).extract(limit).flatten())')"
