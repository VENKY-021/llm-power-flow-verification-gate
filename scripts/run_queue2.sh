#!/bin/bash
# Queue 2 (replaces run_e1_all.sh and run_e2_llm.sh): per model, E1 then E2, largest model first. Resumable.
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
# wait for the E1 job that is still running from the first queue
while ps -ef | grep -q "[e]1_run.py"; do sleep 30; done
for m in qwen2.5:7b qwen2.5:3b qwen2.5:1.5b; do
  for w in W2 W3 W1; do $PY -W ignore e1_run.py $m $w 2>/dev/null; done
  until [ -f ../results/e2/detect_case14.json ]; do sleep 60; done
  for w in W2 W3 W1; do $PY -W ignore e2_llm.py $m $w case14 2>/dev/null; done
done
for w in W2 W3; do $PY -W ignore e1_run.py llama3.2:3b $w 2>/dev/null; done
echo QUEUE2_DONE
