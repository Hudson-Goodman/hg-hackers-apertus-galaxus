#!/usr/bin/env bash
# usage: jobstat.sh <job id> [n log lines]
export HF_TOKEN=$(tr -d "[:space:]" < ~/galaxus/.hf_job_token); H=~/galaxus/.venv-fork/bin/hf
$H jobs inspect Ogno/$1 2>/dev/null | python3 -c "import json,sys; j=json.load(sys.stdin); j=j[0] if isinstance(j,list) else j; print(\"STATUS\", j.get(\"status\"))" 2>/dev/null || $H jobs ps --namespace Ogno -a 2>&1 | grep ${1:0:8}
timeout 40 $H jobs logs Ogno/$1 2>&1 | grep -v -E "it/s\]|s/it\]|Warning|warn\(" | tail -${2:-15} | cut -c1-250
