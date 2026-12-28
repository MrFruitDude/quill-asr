#!/bin/sh
# The accuracy work, one queue ticket, at most 15 minutes a turn if others wait. Finished parts are skipped. Everything in
# out/ is made on one machine, the fp32 reference included. Exit code 3: turn over, more to do.
set -eu
cd "$(dirname "$0")/.."
TURN_START=$(date +%s)
export TURN_START MEMORY_GB=3 FREE_GB=6
M=../models/cohere-transcribe-2.0-nano
UV="nice -n 5 uv run --no-project --python 3.12 --with torch --with numpy --with soundfile python3 -I"
mkdir -p out
python3 -I scripts/turn.py
[ -e out/tested ] || { $UV scripts/test_fit.py; touch out/tested; }
python3 -I scripts/plans.py scripts
$UV scripts/fit.py $M data/meta.jsonl fit
$UV scripts/run.py $M bench/sets/practice/manifest.jsonl out/practice.jsonl scripts/texts.json --fit fit
if [ ! -e out/practice.md ] || [ out/practice.jsonl -nt out/practice.md ]; then
  python3 -I scripts/export.py out/practice.jsonl out/practice
  nice -n 5 uv run --no-project --python 3.12 --with kaldialign --with regex --with numpy \
    python3 -I bench/tools/score.py practice out/practice/fp32.jsonl $(ls out/practice/*.jsonl | grep -v fp32) > out/practice.md
fi
cat out/practice.md
$UV scripts/run.py $M data/meta.jsonl out/sens.jsonl scripts/sens.json --split probe --fit fit
$UV scripts/run.py $M data/meta.jsonl out/lang.jsonl scripts/texts.json --split lang --fit fit
du -sh .
echo ALL DONE
