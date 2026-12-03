#!/bin/bash
# Revision round 1: E2 with the three large API models on 100 records (10 per subclass), five workflows.
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
run_model () {
  for w in W2 W3 W2K W3K W1; do $PY -W ignore e2_llm.py $1 $w case14 2>>../notes/logs/api_err_e2_$1.log; done
}
run_model deepseekv4.1-flash-1017 > ../notes/logs/api_e2_deepseek.log 2>&1 &
run_model glm5.3-flash > ../notes/logs/api_e2_glm.log 2>&1 &
run_model sarvam-105b > ../notes/logs/api_e2_sarvam.log 2>&1 &
wait
echo API_E2_DONE
