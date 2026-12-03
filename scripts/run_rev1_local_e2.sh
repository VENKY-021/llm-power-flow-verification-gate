#!/bin/bash
# Revision round 1: local 7B knowledge conditions on the original 40 E2 records, after the local E1 queue.
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
until grep -q REV1_E1_DONE ../notes/logs/rev1_e1.log; do sleep 60; done
for w in W2K W3K; do E2_REPS=40 $PY -W ignore e2_llm.py qwen2.5:7b $w case14 2>/dev/null; done
echo REV1_LOCAL_E2_DONE
