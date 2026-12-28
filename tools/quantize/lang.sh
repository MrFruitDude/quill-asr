#!/bin/sh
# The 14-language clips on the MacBook, with an fp32 reference of its own. One ticket, at most 15 minutes a turn if others wait.
set -eu
cd "$(dirname "$0")/.."
TURN_START=$(date +%s)
export TURN_START MEMORY_GB=6
FREE_GB=8 python3 -I scripts/turn.py
export FREE_GB=7
M=../models/cohere-transcribe-2.0-nano
[ "$(stat -f %z $M/model.safetensors)" = 912147414 ] || { echo "the shared model is not complete"; exit 6; }
mkdir -p out
python3 -I scripts/plans.py scripts
nice -n 10 uv run --no-project --python 3.12 --with torch --with numpy --with soundfile python3 -I \
  scripts/run.py $M data/meta.jsonl out/lang.jsonl scripts/lang.json --split lang --fit fit
du -sh .
df -h . | tail -1
echo ALL DONE
