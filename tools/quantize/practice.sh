#!/bin/sh
# MacBook, one ticket, at most 15 minutes a turn if others wait: the all-4 file for the engine, then word error on `practice`
# against an fp32 reference made here.
set -eu
cd "$(dirname "$0")/.."
TURN_START=$(date +%s)
export TURN_START MEMORY_GB=6
FREE_GB=8 python3 -I scripts/turn.py
export FREE_GB=7
M=../models/cohere-transcribe-2.0-nano
[ "$(stat -f %z $M/model.safetensors)" = 912147414 ] || { echo "the shared model is not complete"; exit 6; }
UV="nice -n 10 uv run --no-project --python 3.12"
T="--with torch --with numpy --with soundfile"
mkdir -p out
python3 -I scripts/plans.py scripts
[ -e nano-q4.quill ] || $UV $T python3 -I scripts/convert.py $M scripts/practice.json all4 nano-q4.quill --fit fit ||
  echo "CONVERTER FAILED, going on with the test"
code=0
$UV $T python3 -I scripts/run.py $M bench/sets/practice/manifest.jsonl out/practice.jsonl scripts/practice.json --fit fit || code=$?
$UV --with kaldialign --with regex --with numpy python3 -I scripts/wer.py bench/tools/score.py practice out/practice.jsonl > out/practice.md.tmp
mv out/practice.md.tmp out/practice.md
sed -n '/^Worst/q;p' out/practice.md
[ $code = 0 ] || exit $code
df -h . | tail -1
echo ALL DONE
