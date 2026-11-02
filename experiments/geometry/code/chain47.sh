#!/usr/bin/env bash
# Exp 47: the unattended chain (resumable): for every network, once its weights are complete in A:\hf\hub ->
# pert47 verify (log), pert47 run K (env K, default 2048: the local speed), table, eval47. Logs in A:/Datasets/AIMO/lastlayer/<net>-pert/.
PY=/a/Dev/AIMO-Interpretability-Challenge-2026/.venv/Scripts/python.exe
CODE=/a/Dev/AIMO-experiments/experiments/geometry/code
export HF_HOME='A:\hf' PYTHONIOENCODING=utf-8
declare -A ID=([qwen]=Qwen/Qwen3.5-4B [skywork]=Skywork/Skywork-OR1-Math-7B [olmo]=allenai/Olmo-3-7B-Think [deepseek]=deepseek-ai/DeepSeek-R1-0528-Qwen3-8B)
ready() {
  $PY -c "
import json, glob, os, sys
d = glob.glob(r'A:/hf/hub/models--%s/snapshots/*' % sys.argv[1].replace('/', '--'))
if not d: sys.exit(1)
ix = os.path.join(d[0], 'model.safetensors.index.json')
fs = set(json.load(open(ix))['weight_map'].values()) if os.path.exists(ix) else {'model.safetensors'}
sys.exit(0 if all(os.path.exists(os.path.join(d[0], f)) for f in fs) else 1)" "$1"
}
for net in ${NETS:-qwen skywork olmo deepseek}; do
  O=/a/Datasets/AIMO/lastlayer/$net-pert; mkdir -p $O
  until ready "${ID[$net]}"; do sleep 60; done
  echo "$(date -u) $net weights ready" >> $O/chain47.log
  [ -s $O/verify47.log ] && grep -q "variants of task 0" $O/verify47.log || $PY $CODE/pert47.py verify $net 3 > $O/verify47.log 2>&1
  $PY $CODE/pert47.py run $net ${K:-2048} 6 >> $O/run47.log 2>&1
  $PY $CODE/pert47.py table $net v1null ${K:-2048} >> $O/chain47.log 2>&1
  [ "${K:-2048}" -gt 2048 ] && export EVAL47_CSV=$O/pert47_k${K}.csv EVAL47_TAG=k${K}_; $PY $CODE/eval47.py $net > $O/eval47${EVAL47_TAG:+_$EVAL47_TAG}.log 2>&1
  echo "$(date -u) $net done" >> $O/chain47.log
done
