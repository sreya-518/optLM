# SGLang CPKS 1111 on one L4, part 2: resume the run from runs/sgl-l4 (sourced by startup_abl.sh).
# Part 1 finished chat rates 0.5-4 of repeat 0, then chat rate 8 hit CUDA OOM in all 5 attempts (same config, same
# failure), which stopped the whole sweep. Here every (repeat, workload, rate) runs on its own so one failing cell no
# longer stops the rest; chat rate 8 gets one attempt per repeat, every other cell up to two.
O=ablations/results/sglang-l4
mkdir -p $O && gsutil -q -m rsync -r gs://$BUCKET/runs/sgl-l4/results/sglang-l4 $O || true
st INSTALLING_SGLANG
if ! { python3 -m venv /opt/sgl-venv && /opt/sgl-venv/bin/pip install -q --upgrade pip uv &&
       VIRTUAL_ENV=/opt/sgl-venv /opt/sgl-venv/bin/uv pip install -q "sglang[all]==0.5.21" httpx; }; then
  finish FAILED_SGLANG_INSTALL
fi
VIRTUAL_ENV=/opt/sgl-venv /opt/sgl-venv/bin/uv pip freeze > /opt/sglang-environment.txt || true
gsutil -q cp /opt/sglang-environment.txt "$OUT/" || true
export SGL_PYTHON=/opt/sgl-venv/bin/python SGL_MEM_FRACTION=0.85
st RUNNING_FULL
# Same protocol as part 1? Then this completed cell is skipped; otherwise start a fresh output directory.
if ! python run_l4_sglang.py --workloads chat --rates 0.5 --repeats 0 --out $O; then
  echo "=== protocol differs from part 1; writing to sglang-l4-part2"; O=ablations/results/sglang-l4-part2
fi
for k in 0 1 2; do for w in chat agent; do for r in 0.5 1 2 4 8; do
  for t in 1 2; do
    if python run_l4_sglang.py --workloads $w --rates $r --repeats $k --out $O; then break; fi
    echo "=== FAILED $w rate=$r repeat=$k try=$t"; push
    if [ "$w$r" = chat8 ]; then break; fi
    sleep 30
  done
done; done; done
push
