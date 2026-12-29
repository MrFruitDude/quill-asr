#!/bin/bash
# Two runs with the same Clang version gave very different speeds. What differs: the state of the Blood program (now, and an earlier one), whether the
# compiler is named or found by Blood itself, or the machine? All four combinations, which compiler made each, its instructions, and three runs.
own=""
while read -r name folder; do [ -d "$folder/blood" ] && own="$folder"; done <<< "$LAB_DIRS"
[ -n "$own" ] || { echo "no version with the Blood program"; exit 2; }
quill="$own/target/release/quill"
here="$(cd "$(dirname "$0")" && pwd)"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
grep -m1 "model name" /proc/cpuinfo
grep -m1 -o 'avx512_vnni' /proc/cpuinfo || echo "no AVX-512 VNNI"
echo "BLOOD_CC=${BLOOD_CC:-unset} BLOOD_CPU=${BLOOD_CPU:-unset}"
ls -l /usr/bin/clang* /usr/local/bin/clang* 2>/dev/null | awk '{print $9, $10, $11}'
QUILL_KERNELS=avx2 "$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill" || exit 2
cp -r "$own/blood" "$work/now"
mkdir "$work/before" && (cd "$work/before" && git init -q . && git apply "$here/before.patch") || exit 2
for state in before now; do
  folder="$work/$state"
  [ -d "$folder/blood" ] && folder="$folder/blood"
  cd "$folder" || exit 2
  for cc in "" "$(readlink -f /usr/bin/clang)"; do
    echo "== $state, compiler ${cc:-found by Blood}"
    if [ -n "$cc" ]; then export BLOOD_CC="$cc"; else unset BLOOD_CC; fi
    "$BLOOD" build quill.main --symbols -o "$work/program" || continue
    readelf -p .comment "$work/program" | grep -i 'clang\|gcc\|lld' | cut -c1-120
    python3 "$own/blood/kernels/instructions.py" "$work/program"
    objdump -d --no-show-raw-insn "$work/program" | grep -o 'vpmaddubsw\|vpdpbusd\|vpmaddwd\|vpackssdw\|zmm' | sort | uniq -c
    for i in 1 2 3; do
      ( TIMEFORMAT='%U s of CPU'; time "$work/program" "$work/m.quill" en < "$LAB_CLIPS/mid11.wav" > /dev/null )
    done
  done
done
