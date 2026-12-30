#!/bin/bash
# The tests of the last version in a build without --release: overflow checks and debug assertions are on, and the compiler puts functions
# together in another way. Unit tests and tests/strict.
set -uo pipefail
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
cd "$dir" || exit 2
bad=0
if ! cargo test --locked --no-run > "$LAB_OUT/build.txt" 2>&1; then
  grep -vE '^ +Compiling' "$LAB_OUT/build.txt" | tail -40; echo "FOUND: does not build without --release"; exit 1
fi
echo "built without --release after $SECONDS s"
cargo test --locked --no-fail-fast > "$LAB_OUT/test.txt" 2>&1 || bad=1
grep -E '^strict: |^test result|panicked at|overflow|FAILED|SIGSEGV|SIGBUS|signal' "$LAB_OUT/test.txt" | sort | uniq -c | sort -rn | head -60
[ $bad = 0 ] && echo "debug: nothing found, after $SECONDS s" || { echo "FOUND: a test fails without --release, after $SECONDS s"; grep -B2 -A12 "panicked at" "$LAB_OUT/test.txt" | head -60; }
exit $bad
