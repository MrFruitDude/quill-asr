#!/bin/bash
# The texts with and without the additions, then what is said about delivery against something true.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
python3 "$here/made_up.py" sounds.safetensors 12 1
"$quill" --model four.packed --json --threads 4 "${clips[@]}" > plain.jsonl
"$quill" --model four.packed --json --threads 4 --sounds sounds.safetensors --delivery "${clips[@]}" > heard.jsonl
python3 "$here/same.py" plain.jsonl heard.jsonl
for more in "" --delivery; do
  "$quill" --model four.packed --profile $more "${clips[@]:0:20}" 2>&1 > /dev/null | grep -E 'Mel|all'
done
[ "$(uname -m)" = x86_64 ] || exit 0
python3 -m venv venv && . venv/bin/activate && pip install -q numpy
echo "ready after $SECONDS s"
python3 "$here/truth.py" "$quill" four.packed words pitch raised whisper
echo "after $SECONDS s"
