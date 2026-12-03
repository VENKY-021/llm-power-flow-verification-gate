#!/bin/bash
# Revision round 1, last local job: 1.5B W2 on the 24 new E1 tasks (after the local E2 queue).
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY to your Python interpreter
until grep -q REV1_LOCAL_E2_DONE ../notes/logs/rev1_local_e2.log; do sleep 60; done
$PY -W ignore e1_run2.py qwen2.5:1.5b W2 5 v1 new 2>/dev/null
echo REV1_POST_DONE
