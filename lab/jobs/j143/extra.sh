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

if grep -qE 'avx512_vnni' /proc/cpuinfo; then
  sizes=("64 by 6:" "by 10:QUILL_BLOCKS=10" "by 15:QUILL_BLOCKS=15" "by 30:QUILL_BLOCKS=30" "32 by 30:QUILL_BLOCKS=30 QUILL_BLOCK=32" "96 by 30:QUILL_BLOCKS=30 QUILL_BLOCK=96")
elif [ "$(uname -m)" = x86_64 ]; then
  sizes=("64:" "32:QUILL_BLOCK=32" "40:QUILL_BLOCK=40" "48:QUILL_BLOCK=48" "96:QUILL_BLOCK=96")
else
  sizes=("32:" "64:QUILL_BLOCK=64" "80:QUILL_BLOCK=80" "96:QUILL_BLOCK=96" "128:QUILL_BLOCK=128")
fi
for model in large small; do
  echo; echo "== $model"
  python3 "$here/variants.py" "$quill" $model.quill 170 "$c/long25.wav" "${sizes[@]}"
done
echo "after $SECONDS s"
