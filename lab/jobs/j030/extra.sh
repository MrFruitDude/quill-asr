#!/bin/bash
# Does the strict check notice mistakes? Every version but the first has one on purpose. Exit 0 only if each is found by the
# part that is meant to find it, and by saying so:
#   v1  a limit for 16-bit sums that is one too high        tests/strict, wrong value
#   v2  one read behind the end of a buffer                 tests/strict, crash
#   v3  a constant changed in its last digit                examples/digest only, tests/strict passes
set -uo pipefail
work=$PWD
missed=0
own=$(while read -r _ dir; do [ -d "$dir/tests/strict" ] && echo "$dir"; done <<< "$LAB_DIRS" | head -1)
while read -r name dir; do
  [ -n "$name" ] || continue
  echo; echo "== $name"
  cd "$dir" || exit 2
  mkdir -p examples
  [ -d tests/strict ] || cp -R "$own/tests/strict" tests/
  [ -d examples/digest ] || cp -R "$own/examples/digest" examples/
  cargo build --release --locked --example digest > "$work/build.txt" 2>&1 || { tail -40 "$work/build.txt"; exit 2; }
  target/release/examples/digest > "$work/digest-$name.txt" 2> "$work/err.txt"; digest=$?
  if [ "$name" = base ]; then continue; fi
  cargo test --release --locked --test strict > "$work/test.txt" 2>&1; strict=$?
  lines=$(diff "$work/digest-base.txt" "$work/digest-$name.txt" | grep -c '^>')
  echo "strict exit $strict, digest exit $digest, $lines lines differ"
  grep -E '^strict: |^test result|panicked|not .*differ|signal|SIG' "$work/test.txt" | cut -c1-220 | head -8
  case $name in
    v1) grep -qE 'value [0-9]+ is .* differ' "$work/test.txt" && [ $strict != 0 ];;
    v2) grep -qE 'SIGSEGV|SIGBUS|signal: (7|11)' "$work/test.txt" && [ $strict != 0 ];;
    v3) [ $strict = 0 ] && [ $digest = 0 ] && [ "$lines" -gt 0 ];;
    *) false;;
  esac && echo "FOUND AS INTENDED" || { echo "MISSED"; missed=1; }
done <<< "$LAB_DIRS"
echo; [ $missed = 0 ] && echo "all mistakes were found" || echo "the check has a hole"
exit $missed
