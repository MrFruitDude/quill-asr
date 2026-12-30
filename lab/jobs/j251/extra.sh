#!/bin/bash
# The test for the sounds of a turn has to fail when an empty turn keeps those of the last one.
set -euo pipefail
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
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
