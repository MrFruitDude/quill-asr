#!/bin/bash
# The program in Blood: every value on two small random networks, odd recordings, tokens and texts on all clips, then CPU time in turns with the Rust
# program, which runs its AVX2 code here too.
export QUILL_KERNELS=avx2
base="" own=""
while read -r name folder; do
  case $name in
    base) base="$folder" ;;
    *) [ -d "$folder/blood" ] && own="$folder" ;;
  esac
done <<< "$LAB_DIRS"
[ -n "$own" ] || { echo "no version with the Blood program"; exit 2; }
quill="${base:-$own}/target/release/quill"
here="$(cd "$(dirname "$0")" && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
grep -m1 "model name" /proc/cpuinfo
"$BLOOD" --version
clang --version | head -1
cd "$own/blood" || exit 2
"$BLOOD" build quill.main -o "$work/program" || exit 2
ls -l "$work/program" | awk '{print $5, "bytes"}'
bad=0
echo "== fast loops against plain ones"
"$BLOOD" test plain_tests.blood --release || bad=1
echo "== small networks, every value"
for s in "0.3 1" "1.45 3" "9.1 5"; do
  set -- $s
  python3 "$here/tiny.py" "$work/a.portable" "$work/a.wav" "$1" "$2" || exit 2
  "$quill" --model "$work/a.portable" --pack "$work/a.quill" || exit 2
  "$quill" --model "$work/a.quill" --json --trace "$work/a.st" "$work/a.wav" > "$work/a.json" || exit 2
  python3 tests/values.py "$work/program" "$work/a.quill" "$work/a.wav" "$work/a.st" "$work/a.json" || bad=1
done
echo "== odd recordings"
python3 tests/input.py "$work/program" "$quill" "$work/a.quill" || bad=1
echo "== the real network"
"$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill" || exit 2
python3 "$here/same.py" "$work/program" "$work/m.quill" "$quill" "$LAB_CLIPS/../clips.json" "$LAB_CLIPS" 9 "$LAB_CLIPS/long25.wav" "$LAB_CLIPS/mid11.wav" || bad=1
exit $bad
