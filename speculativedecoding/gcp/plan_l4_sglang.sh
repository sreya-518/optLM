# SGLang CPKS 1111 on one L4: engine comparison to the vLLM L4 four-factor ablation (sourced by startup_abl.sh).
O=ablations/results/sglang-l4
st INSTALLING_SGLANG
if ! { python3 -m venv /opt/sgl-venv && /opt/sgl-venv/bin/pip install -q --upgrade pip uv &&
       VIRTUAL_ENV=/opt/sgl-venv /opt/sgl-venv/bin/uv pip install -q "sglang[all]==0.5.21" httpx; }; then
  finish FAILED_SGLANG_INSTALL
fi
VIRTUAL_ENV=/opt/sgl-venv /opt/sgl-venv/bin/uv pip freeze > /opt/sglang-environment.txt || true
gsutil -q cp /opt/sglang-environment.txt "$OUT/" || true
export SGL_PYTHON=/opt/sgl-venv/bin/python
st PILOT
ok=
for mf in 0.85 0.82 0.88; do
  export SGL_MEM_FRACTION=$mf
  for t in 1 2 3; do
    if python run_l4_sglang.py --pilot --rates 1 --out $O/pilot-mf$mf && python check_kv.py $O/pilot-mf$mf 26112; then
      ok=1; break
    fi
    echo "PILOT RETRY mf=$mf t=$t"; push; sleep 60
  done
  if [ -n "$ok" ]; then break; fi
done
if [ -z "$ok" ]; then finish PILOT_FAILED; fi
echo "=== using SGL_MEM_FRACTION=$SGL_MEM_FRACTION"
st RUNNING_FULL
for t in 1 2 3 4 5; do
  if python run_l4_sglang.py --repeats 0 1 2 --out $O; then break; fi
  echo "FULL RETRY $t"; push; sleep 60
done
push
