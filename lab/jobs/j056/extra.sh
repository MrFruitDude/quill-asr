#!/bin/bash
# Only CPU time: the generated program in turns with base and with two Rust versions that use the same ideas. Two clips.
gen="" programs=()
while read -r name folder; do
  [ -n "$folder" ] || continue
  [ -f "$folder/binary/build.py" ] && gen="$folder"
  [ -x "$folder/target/release/quill" ] || { echo "no program for $name"; exit 2; }
  [ -f "$folder/binary/build.py" ] || programs+=("$name=$folder/target/release/quill")
done <<< "$LAB_DIRS"
quill="$gen/target/release/quill" # this version changes nothing in the Rust code, so this is base
here="$(cd "$(dirname "$0")" && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
grep -m1 "model name" /proc/cpuinfo
"$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill" || exit 2
cd "$gen/binary" || exit 2
python3 build.py "$work/m.quill" "$work/generated" || exit 2
python3 build.py "$work/m.quill" "$work/generated-32" batch=32 || exit 2
python3 build.py "$work/m.quill" "$work/generated-part3" part=3 || exit 2
for clip in long25 mid11; do
  python3 "$here/turns.py" "$work/m.quill" "$LAB_CLIPS/$clip.wav" 11 "unchanged=$quill" "${programs[@]}" "$work/generated" "$work/generated-32" "$work/generated-part3" "unchanged-again=$quill" || exit 1
done
