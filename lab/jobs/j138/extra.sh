#!/bin/bash
# The 2B model in 4 bits (plain rounding): how fast, how much memory, and which block sizes suit its wider layers.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
. "$here/fetch_large.sh"
python3 "$here/measure.py" /dev/null "$quill" --model large --bits 4 --pack large.quill || exit 1
rm large/model.safetensors
ls -l large.quill | awk '{print "packed:", $5 / 1e6, "MB"}'
"$quill" --model "$LAB_MODEL" --bits 4 --pack small.quill
echo "packed after $SECONDS s"
c="$LAB_CLIPS"
python3 "$here/measure.py" /dev/null "$quill" --model large.quill --language en "$c/long25.wav"
python3 "$here/measure.py" /dev/null "$quill" --model large.quill --language en --threads 4 "$c/long75.wav"

if [ "$(uname -m)" = x86_64 ]; then
  sizes=("64:" "16:QUILL_BLOCK=16" "32:QUILL_BLOCK=32" "48:QUILL_BLOCK=48" "96:QUILL_BLOCK=96" "128:QUILL_BLOCK=128")
  narrow=("64:" "64 by 3:QUILL_BLOCKS=3" "64 by 4:QUILL_BLOCKS=4" "64 by 10:QUILL_BLOCKS=10" "64 by 30:QUILL_BLOCKS=30" "32 by 10:QUILL_BLOCK=32 QUILL_BLOCKS=10")
else
  sizes=("32:" "8:QUILL_BLOCK=8" "16:QUILL_BLOCK=16" "24:QUILL_BLOCK=24" "48:QUILL_BLOCK=48" "64:QUILL_BLOCK=64" "96:QUILL_BLOCK=96")
  narrow=()
fi
echo; echo "== large, usual kernels of this CPU"
python3 "$here/variants.py" "$quill" large.quill 200 "$c/long25.wav" "${sizes[@]}"
if [ ${#narrow[@]} -gt 0 ] && grep -qE 'avx512_vnni' /proc/cpuinfo; then
  echo; echo "== large, blocks of 128 inputs per pass"
  python3 "$here/variants.py" "$quill" large.quill 150 "$c/long25.wav" "${narrow[@]}"
fi
echo; echo "== small, usual kernels of this CPU"
python3 "$here/variants.py" "$quill" small.quill 60 "$c/long25.wav" "${sizes[@]}"
echo "after $SECONDS s"
