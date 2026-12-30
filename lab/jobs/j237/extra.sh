#!/bin/bash
# 1. The texts with the second network and delivery are those without, and all times make sense. 2. Without the two repairs, their tests have to fail.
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
two="words_keep_their_times a_phrase_holds_its_words"
cargo test --release --locked --lib -- $two --nocapture 2>&1 | grep -E 'tokens after|test '
cp src/decoder.rs right-decoder.rs
sed -i '/self.frames.truncate(/d' src/decoder.rs
sed -i 's/let start = these.iter().fold(.*/let start = these[0].start;/; s/let end = these.iter().fold(.*/let end = these[these.len() - 1].end;/' src/delivery.rs
cmp -s src/decoder.rs right-decoder.rs && { echo "FAILED: nothing was changed"; exit 1; }
if cargo test --release --locked --lib -- $two --nocapture > broken.txt 2>&1; then echo "FAILED: the tests do not notice the faults"; exit 1; fi
grep -E '^error|tokens after|panicked|left:|right:|^test ' broken.txt | head -20
[ "$(grep -c '^test .*[.][.][.] FAILED' broken.txt)" = 2 ] || { echo "FAILED: not both tests notice their fault"; exit 1; }
echo "without the repairs both tests fail, as they should"
