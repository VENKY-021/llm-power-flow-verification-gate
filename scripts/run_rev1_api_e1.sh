#!/bin/bash
# Revision round 1: the three large API models (Sarvam v2, low reasoning, capped spend) on E1.
# Per model: W2 and W3 with budget 5 on all 48 tasks (logged), W1 on the 12 tasks of the 14- and 39-bus systems.
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
run_model () {
  m=$1
  for w in W2 W3; do $PY -W ignore e1_run2.py $m $w 5 v1 2>>../notes/logs/api_err_$m.log; done
  $PY -W ignore e1_run.py $m W1 2>>../notes/logs/api_err_$m.log
}
run_model deepseekv4.1-flash-1017 > ../notes/logs/api_e1_deepseek.log 2>&1 &
run_model glm5.3-flash > ../notes/logs/api_e1_glm.log 2>&1 &
run_model sarvam-105b > ../notes/logs/api_e1_sarvam.log 2>&1 &
wait
echo API_E1_DONE
