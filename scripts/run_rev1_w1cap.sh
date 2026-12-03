#!/bin/bash
# W1 rerun for the two API models that exhausted the 6,000-token output cap while reasoning (empty answers).
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
for m in deepseekv4.1-flash-1017 sarvam-105b; do API_MAX_TOKENS=32000 $PY -W ignore e1_run.py $m W1 2>&1 | tail -30; done
echo W1CAP_DONE
