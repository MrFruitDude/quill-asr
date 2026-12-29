#!/bin/bash
# The program written byte by byte against the Rust program: a small network value by value, then the real one on all clips, then time.
dir=""
while read -r name folder; do
  [ -f "$folder/binary/build.py" ] && dir="$folder"
done <<< "$LAB_DIRS"
[ -n "$dir" ] || { echo "no folder with binary/build.py in: $LAB_DIRS"; exit 2; }
quill="$dir/target/release/quill"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$dir/binary" || exit 2
grep -m1 "model name" /proc/cpuinfo
python3 --version
python3 check_encoding.py
echo "== small networks, every value"
for t in "a 0.30 1" "b 0.47 2"; do
  set -- $t
  python3 tiny.py "$work/$1.portable" "$work/$1.wav" "$2" "$3"
  "$quill" --model "$work/$1.portable" --pack "$work/$1.quill"
  "$quill" --model "$work/$1.quill" --json --trace "$work/$1.st" "$work/$1.wav" > "$work/$1.json"
  timeout 240 python3 test_program.py "$work/$1.quill" "$work/$1.wav" "$work/$1.st" "$work/$1.json"
done
echo "== the real one"
"$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill" || exit 2
python3 build.py "$work/m.quill" "$work/program" || exit 2
python3 check_encoding.py "$work/program"
timeout 500 python3 same.py "$work/program" "$work/m.quill" "$quill" "$LAB_CLIPS/../clips.json" "$LAB_CLIPS" 7 "$LAB_CLIPS/long25.wav" "$LAB_CLIPS/mid11.wav"
