# usage: bash launch.sh RUN [flex|std|spot] [HOURS]   -> one L4 VM named RUN; retries all zones until created
RUN=${1:?run}; MODE=${2:-flex}; HOURS=${3:-24}
gsutil -q cp gs://coms4995-optlm-runs/startup_abl.sh /tmp/startup.sh
ZONES="us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-east1-b us-east1-c us-east1-d us-west1-a us-west1-b us-west4-a us-west4-c europe-west4-a europe-west4-b europe-west4-c europe-west1-b europe-west1-c"
case $MODE in
  flex) P="--provisioning-model=FLEX_START --request-valid-for-duration=1h --reservation-affinity=none";;
  spot) P="--provisioning-model=SPOT";;
  *)    P="--provisioning-model=STANDARD";;
esac
for pass in $(seq 1 ${PASSES:-1}); do
 for Z in $ZONES; do
  R=${Z%-*}
  echo ">>> pass $pass $MODE $Z"
  if gcloud compute instances create $RUN --zone=$Z --machine-type=g2-standard-8 --no-address \
     --image-project=deeplearning-platform-release --image-family=common-cu129-ubuntu-2204-nvidia-580 \
     --boot-disk-size=150GB $P --instance-termination-action=DELETE --max-run-duration=${HOURS}h \
     --maintenance-policy=TERMINATE --scopes=storage-rw --tags=abl-ssh \
     --metadata=bucket=coms4995-optlm-runs,run_id=$RUN --metadata-from-file=startup-script=/tmp/startup.sh 2>/tmp/err.txt; then
    echo "CREATED $MODE $Z"
    if ! gcloud compute routers describe nat-r --region=$R >/dev/null 2>&1; then
      gcloud compute routers create nat-r --network=default --region=$R -q >/dev/null &&
      gcloud compute routers nats create nat-c --router=nat-r --region=$R --auto-allocate-nat-external-ips --nat-all-subnet-ip-ranges -q >/dev/null
      gcloud compute networks subnets update default --region=$R --enable-private-ip-google-access -q >/dev/null
    fi
    gcloud compute instances list --format='value(name,zone,status)'; exit 0
  fi
  grep -oE "reason: [a-zA-Z_]+|Quota '[A-Z_0-9]+' exceeded|message: [^\n]{0,140}" /tmp/err.txt | head -2
 done
 sleep ${SLEEP:-60}
done
echo "NOT CREATED"
