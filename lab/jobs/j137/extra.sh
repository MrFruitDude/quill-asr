#!/bin/bash
# The published 2B model in 32 bits: the same tokens as the original code? x86 takes one way to write, ARM the other, for time's sake.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
[ "$(uname -m)" = x86_64 ] && mode=verbatim || mode=clean
free -m | head -2
. "$here/fetch_large.sh"
python3 -m venv venv && . venv/bin/activate
pip install -q --extra-index-url https://download.pytorch.org/whl/cpu torch numpy safetensors transformers==5.27.1 2>&1 | tail -3
python3 "$here/same_tokens.py" list large/tests/samples.json "$LAB_CLIPS" list.jsonl || exit 1
echo "ready after $SECONDS s"

clips=$(python3 -c "
import json
for r in map(json.loads, open('list.jsonl')): print('--language', r['language'], r['path'])")
export QUILL_ATTENTION=f32
# shellcheck disable=SC2086
python3 "$here/measure.py" ours.jsonl "$quill" --model large --bits 32 --threads 4 --json --$mode $(tr '\n' ' ' <<< "$clips")
echo "exit $?, after $SECONDS s"
MODES=$mode timeout $((1000 - SECONDS)) python3 "$here/reference.py" large --texts list.jsonl reference.jsonl | tail -1
echo "exit ${PIPESTATUS[0]}, after $SECONDS s"
python3 "$here/same_tokens.py" compare list.jsonl reference.jsonl ours.jsonl large/tests/samples.json $mode
