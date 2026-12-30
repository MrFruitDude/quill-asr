#!/bin/bash
# The texts have to be the same with the second network and with delivery as without them: as usual, with several threads, and in little memory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
"$quill" --model four.packed --json --threads 4 "${clips[@]}" > plain.jsonl
for layers in 3,6 1,23,24; do
  python3 "$here/made_up.py" sounds.safetensors $layers 3
  "$quill" --model four.packed --json --threads 3 --sounds sounds.safetensors --delivery "${clips[@]}" > heard-$layers.jsonl
done
python3 "$here/same.py" plain.jsonl heard-*.jsonl
few=("${clips[@]:0:12}")
"$quill" --model four.packed --json "${few[@]}" > few.jsonl
python3 "$here/made_up.py" sounds.safetensors 3,6 3
"$quill" --model four.packed --json --sounds sounds.safetensors --delivery "${few[@]}" > large.jsonl
"$quill" --model four.packed --json --sounds sounds.safetensors --delivery --memory 64 "${few[@]}" > small.jsonl
python3 "$here/same.py" few.jsonl large.jsonl small.jsonl
cmp large.jsonl small.jsonl && echo "with 64 MiB: the same sounds, times and values too"
