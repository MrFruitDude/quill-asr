#!/bin/bash
# --states writes one file per clip. It has to say so when two clips would share one, and when a limit for the memory is given.
set -euo pipefail
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
clips=("$LAB_CLIPS"/*.wav)
mkdir -p one two out
cp "${clips[0]}" one/same.wav
cp "${clips[1]}" two/same.wav
cp "${clips[0]}" one/a.1.wav
cp "${clips[1]}" one/a.2.wav
refused() {
  if "$quill" --model four.packed "$@" > said.txt 2>&1; then echo "FAILED: accepted: $*"; exit 1; fi
  cat said.txt
  [ -z "$(ls out)" ] || { echo "FAILED: something was written"; exit 1; }
}
refused --states 3,6:out one/same.wav two/same.wav
refused --states 3,6:out one/a.1.wav one/a.2.wav
refused --states 3,6:out --memory 64 one/same.wav
"$quill" --model four.packed --states 3,6:out one/same.wav one/a.1.wav | cut -c1-120
ls -l out | awk '{print $5, $9}'
[ "$(ls out | wc -l)" = 2 ] || { echo "FAILED: not two files"; exit 1; }
# The help ends with an error code, as for a wrong option.
"$quill" --help > help.txt 2>&1 || true
grep -A2 -e '--sounds FILE' help.txt
grep -q 'on trial, made for meetings' help.txt || { echo "FAILED: the help does not say on trial"; exit 1; }
echo passed
