#!/bin/bash
# Revision round 1, E1 remainder (re-prioritised 04:55 for run time): prompt variants v2, v3 for 7B W2 (budget 3) on
# the six first-round 14-bus tasks; 3B W2 on the 24 new tasks.
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
for v in v2 v3; do $PY -W ignore e1_run2.py qwen2.5:7b W2 3 $v orig:case14 2>/dev/null; done
$PY -W ignore e1_run2.py qwen2.5:3b W2 5 v1 new 2>/dev/null
echo REV1_E1_DONE
