#!/bin/bash
# The 2B model in 4 bits under hard memory limits, weights not cached: the program as it is, and the one that reads layer by layer.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
now=$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS")/target/release/quill
new=$(awk '$1 == "v2" {print $2}' <<< "$LAB_DIRS")/target/release/quill
. "$here/fetch_large.sh"
"$now" --model large --bits 4 --pack large.quill
rm large/model.safetensors
model=$PWD/large.quill
echo "packed after $SECONDS s"
curve() { sudo systemd-run --scope -q -p Delegate=yes python3 -I "$here/limit.py" "$@"; }
c=$LAB_CLIPS
for clip in long25 long75; do
  curve cold 0,256,128,112,104,96 "$c/$clip.wav" 1 "now=$now=$model"
  curve cold 0,256,128,112,104,100,96,88,80,72,64 "$c/$clip.wav" 1 "layers=$new=$model=--memory {limit}" | sed 's/^layers  *\(\S*\)  *0 .*/(0: not a limit)/'
done
curve cold 100,88,72,64 "$c/mid11.wav" 1 "layers=$new=$model=--memory {limit}"
echo "after $SECONDS s"
