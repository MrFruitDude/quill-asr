#!/bin/bash
# What the program writes with --states is what its second network reads. And how fast that is.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
python3 -m venv venv && . venv/bin/activate && pip install -q numpy
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
mkdir -p states
python3 "$here/made_up.py" sounds.safetensors 3,6 3
"$quill" --model four.packed --json --sounds sounds.safetensors "${clips[@]}" > heard.jsonl
time "$quill" --model four.packed --states 3,6:states "${clips[@]}" > states.jsonl
time "$quill" --model four.packed "${clips[@]}" > /dev/null
python3 "$here/states_check.py" sounds.safetensors states.jsonl states heard.jsonl
if "$quill" --model four.packed --states 6,3:states "${clips[0]}" 2> error.txt; then echo "FAILED: took layers in the wrong order"; exit 1; fi
cat error.txt
