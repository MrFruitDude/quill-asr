#!/bin/bash
# Live calls that also listen for sounds: the same words, sounds that do not depend on who looks when, and what it costs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
clips=("${clips[@]:0:40}")
python3 "$here/made_up.py" sounds.safetensors 3,6 3
run() { local out=$1; shift; "$quill" --model four.packed --live --json --threads 2 "$@" "${clips[@]}" > "$out"; }
run plain.jsonl
run plain-waits.jsonl --wait
for network in "3,6 3" "12 4" "5,11,12 4" "1 4"; do
  echo "layers and seed: $network"
  python3 "$here/made_up.py" sounds.safetensors $network
  run heard.jsonl --sounds sounds.safetensors
  run late.jsonl --sounds sounds.safetensors --early off
  python3 "$here/live_same.py" plain.jsonl heard.jsonl late.jsonl
  run waits.jsonl --sounds sounds.safetensors --wait
  run late-waits.jsonl --sounds sounds.safetensors --wait --early off
  python3 "$here/live_same.py" plain-waits.jsonl waits.jsonl late-waits.jsonl
  python3 "$here/live_ends.py" heard.jsonl waits.jsonl | tee ends.txt
  [ "$network" != "12 4" ] || grep -qE ' [1-9][0-9]* earlier sounds compared' ends.txt || { echo "FAILED: nothing was compared"; exit 1; }
done
python3 "$here/made_up.py" sounds.safetensors 12 4
python3 "$here/made_up.py" high.safetensors 3,13 4
if run high.jsonl --sounds high.safetensors 2> high.txt; then echo "FAILED: layer 13 is not in the lower half"; exit 1; fi
cat high.txt
[ "$(wc -l < high.txt)" = 1 ] || { echo "FAILED: it should say so once"; exit 1; }
for more in "" "--sounds sounds.safetensors"; do
  echo "two calls at once $more"
  python3 "$dir/tests/serve.py" "$quill" four.packed en "${clips[0]}" "${clips[1]}" $more | grep -E 'early texts|agree'
done
echo "processor time, three times each, one thread"
for i in 1 2 3; do
  for more in "" "--sounds sounds.safetensors"; do
    "$quill" --model four.packed --live --threads 1 --early off --profile $more "${clips[@]}" 2>&1 > /dev/null | grep -E 'times real time|Sounds' | tr '\n' ' '
    echo "$more"
  done
done
cd "$dir"
test=sounds_belong_to_their_turn
cargo test --release --locked --lib -- $test 2>&1 | grep '^test '
awk '/It may be a turn in which nothing came/ {getline; next} {print}' src/live.rs > changed.rs
[ "$(diff src/live.rs changed.rs | grep -c '^<')" = 2 ] || { echo "FAILED: the wrong lines"; exit 1; }
mv changed.rs src/live.rs
if cargo test --release --locked --lib -- $test > broken.txt 2>&1; then echo "FAILED: the test does not notice"; exit 1; fi
grep -E '^error|panicked|^test ' broken.txt
grep -q "^test .*$test ... FAILED" broken.txt || { echo "FAILED: it fails for another reason"; exit 1; }
echo passed
