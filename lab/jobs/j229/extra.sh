#!/bin/bash
# 1. The texts with the second network and delivery are those without. 2. Without the line that takes frames back, the new test has to fail.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
"$quill" --model four.packed --json --threads 4 "${clips[@]}" > plain.jsonl
python3 "$here/made_up.py" sounds.safetensors 3,6 3
"$quill" --model four.packed --json --threads 4 --sounds sounds.safetensors --delivery "${clips[@]}" > heard.jsonl
python3 "$here/same.py" plain.jsonl heard.jsonl
cd "$dir"
cargo test --release --locked --lib words_keep_their_times -- --nocapture 2>&1 | grep -E 'tokens after|test result'
sed -i '/self.frames.truncate(/d' src/decoder.rs
if cargo test --release --locked --lib words_keep_their_times -- --nocapture > broken.txt 2>&1; then echo "FAILED: the test does not notice the fault"; exit 1; fi
grep -E 'tokens after|tokens without a frame|panicked|test result|error' broken.txt | head -5
echo "without the repair the test fails, as it should"
