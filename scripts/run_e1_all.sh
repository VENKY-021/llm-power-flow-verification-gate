#!/bin/bash
# E1 queue: every model x workflow over the 24 tasks (resumable)
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
for m in qwen2.5:7b qwen2.5:3b qwen2.5:1.5b llama3.2:3b; do
  for w in W2 W3 W1; do
    $PY -W ignore e1_run.py $m $w 2>/dev/null
  done
done
echo E1_DONE
