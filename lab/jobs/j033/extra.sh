#!/bin/bash
# The generated program: every value on small networks, tokens on all clips, then CPU time in turns with base and with two Rust versions that use the same ideas.
gen="" base="" others=()
while read -r name folder; do
  case $name in
    base) base="$folder" ;;
    *) if [ -f "$folder/binary/build.py" ]; then gen="$folder"; else others+=("$folder"); fi ;;
  esac
done <<< "$LAB_DIRS"
echo "$LAB_DIRS" | sed 's/ .*src/ src/'
quill="${base:-$gen}/target/release/quill"
here="$(cd "$(dirname "$0")" && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$gen/binary" || exit 2
echo "== a small network, every value, in two settings"
python3 tiny.py "$work/a.portable" "$work/a.wav" 1.45 3
"$quill" --model "$work/a.portable" --pack "$work/a.quill"
"$quill" --model "$work/a.quill" --json --trace "$work/a.st" "$work/a.wav" > "$work/a.json"
for s in "batch=64" "batch=16 part=2 unroll=32 most=0"; do
  echo "-- $s"
  timeout 150 python3 test_program.py "$work/a.quill" "$work/a.wav" "$work/a.st" "$work/a.json" $s || echo "SMALL NETWORK DIFFERS"
done
echo "== the real one"
"$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill" || exit 2
python3 build.py "$work/m.quill" "$work/program" || exit 2
python3 check_encoding.py "$work/program"
timeout 300 python3 same.py "$work/program" "$work/m.quill" "$quill" "$LAB_CLIPS/../clips.json" "$LAB_CLIPS"
code=$?
python3 build.py "$work/m.quill" "$work/program-32" batch=32 > /dev/null
python3 build.py "$work/m.quill" "$work/program-part3" part=3 > /dev/null
python3 "$here/turns.py" "$work/m.quill" "$LAB_CLIPS/long25.wav" 9 "base=$quill" "${others[@]/%//target/release/quill}" "$work/program" "$work/program-32" "$work/program-part3" "base-again=$quill"
exit $code
