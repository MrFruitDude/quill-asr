#!/bin/bash
# The texts have to be the same with the second network as without it, whatever layer it reads.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
echo "${#clips[@]} clips"
"$quill" --model four.packed --json "${clips[@]}" > plain.jsonl
for layer in 1 12 24; do
  python3 "$here/made_up.py" sounds-$layer.safetensors $layer $layer
  "$quill" --model four.packed --json --threads 2 --sounds sounds-$layer.safetensors "${clips[@]}" > heard-$layer.jsonl
done
python3 "$here/same.py" plain.jsonl heard-1.jsonl heard-12.jsonl heard-24.jsonl
"$quill" --model four.packed --profile --sounds sounds-12.safetensors "${clips[0]}" 2>&1 > /dev/null | grep -E 'Sounds|all'
if "$quill" --model four.packed --sounds "${clips[0]}" "${clips[0]}" 2> error.txt; then echo "FAILED: took a wrong file"; exit 1; fi
cat error.txt
