#!/bin/bash
# The texts have to be the same with the second network as without it, whatever layers it reads, and with several threads.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
"$quill" --model four.packed --json --threads 4 "${clips[@]}" > plain.jsonl
for layers in 3,6 24 1,23,24; do
  python3 "$here/made_up.py" sounds.safetensors $layers 3
  "$quill" --model four.packed --json --threads 3 --sounds sounds.safetensors --delivery "${clips[@]}" > heard-$layers.jsonl
done
python3 "$here/same.py" plain.jsonl heard-*.jsonl
python3 "$here/made_up.py" sounds.safetensors 3,6 1
for more in "" "--sounds sounds.safetensors" "--sounds sounds.safetensors --delivery"; do
  "$quill" --model four.packed --profile $more "${clips[@]:0:20}" 2>&1 > /dev/null | grep -E 'Mel|Sounds|all'
done
