#!/bin/bash
# E2 LLM queue: starts after the E1 queue has finished (one model on the CPU at a time)
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
until grep -q E1_DONE ../notes/logs/e1.log; do sleep 60; done
for m in qwen2.5:7b qwen2.5:3b qwen2.5:1.5b; do
  for w in W2 W3 W1; do
    $PY -W ignore e2_llm.py $m $w case14 2>/dev/null
  done
done
echo E2LLM_DONE
