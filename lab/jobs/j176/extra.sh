#!/bin/bash
# How often a manner of speaking is named without a reason: one reader alone, and four people on one track.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill
"$quill" --model "$LAB_MODEL" --bits 4 --pack four.packed
python3 -m venv venv && . venv/bin/activate && pip install -q numpy
command -v ffmpeg > /dev/null || { sudo apt-get update -qq && sudo apt-get install -y -qq ffmpeg > /dev/null; }
echo "ready after $SECONDS s"
python3 "$here/truth.py" "$quill" four.packed alone
echo "after $SECONDS s"
python3 "$here/truth.py" "$quill" four.packed turns
echo "after $SECONDS s"
