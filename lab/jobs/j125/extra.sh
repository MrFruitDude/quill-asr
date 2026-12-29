#!/bin/bash
# Which compilers turn the loops of the Blood program into the intended instructions, and what does it cost if one does not? Every Clang of this machine:
# the instructions, the values on a small network, and CPU time in turns with the Rust program, which runs its AVX2 code here too.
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
cd "$own/blood" || exit 2
python3 "$here/tiny.py" "$work/a.portable" "$work/a.wav" 1.45 3 || exit 2
"$quill" --model "$work/a.portable" --pack "$work/a.quill" || exit 2
"$quill" --model "$work/a.quill" --json --trace "$work/a.st" "$work/a.wav" > "$work/a.json" || exit 2
"$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill" || exit 2
bad=0
# Clang as it is called without a number, and those with one.
for cc in $(ls /usr/bin/clang /usr/bin/clang-[0-9]* 2>/dev/null | xargs -n1 readlink -f | sort -u); do
  echo "== $("$cc" --version | head -1)"
  BLOOD_CC="$cc" "$BLOOD" build quill.main --symbols -o "$work/program" || { bad=1; continue; }
  python3 kernels/instructions.py "$work/program"
  python3 tests/values.py "$work/program" "$work/a.quill" "$work/a.wav" "$work/a.st" "$work/a.json" || bad=1
  "$work/program" "$work/m.quill" en clock < "$LAB_CLIPS/long25.wav" 2>&1 >/dev/null | tail -13
  echo '[{"file": "mid11.wav", "lang": "en", "clean": false}]' > "$work/one.json"
  python3 "$here/same.py" "$work/program" "$work/m.quill" "$quill" "$work/one.json" "$LAB_CLIPS" 7 "$LAB_CLIPS/long25.wav" || bad=1
done
exit $bad
