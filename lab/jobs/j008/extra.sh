#!/bin/bash
# Writes every clip again from the same encoder frames with right and wrong guesses, and compares live calls with and without them.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
dir=$(echo "$LAB_DIRS" | tr ';' '\n' | awk '$1 == "v2" { print $2 }')
[ -n "$dir" ] || { [ -f "$LAB_DIRS" ] && dir=$(awk '$1 == "v2" { print $2 }' "$LAB_DIRS"); }
quill=$(find "$dir/target" -type f -name quill -path '*release/quill' | head -1)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
"$quill" --model "$LAB_MODEL" --bits 4 --pack "$work/m.quill"
python3 -I - "$LAB_CLIPS/../clips.json" "$LAB_CLIPS" > "$work/args" << 'END'
import json, sys
for i, c in enumerate(json.load(open(sys.argv[1]))):
    print("--clean" if i % 4 == 3 else "--verbatim", "--language", c["lang"], f"{sys.argv[2]}/{c['file']}", sep="\n")
END
mapfile -t args < "$work/args"
echo "right and wrong guesses, all clips, every fourth one with --clean"
QUILL_CHECK=right0,right1,right2,right3,right5,right7,right11,right15,wrong7,wrong3,drop7,double7,all7,end7,before7 \
  taskset -c 0 "$quill" --model "$work/m.quill" "${args[@]}" > /dev/null 2> "$work/check"
grep -v '^CHECK' "$work/check" | head -5 || true
python3 -I "$here/sum_check.py" "$work/check"
echo
clips=("$LAB_CLIPS"/long*.wav "$LAB_CLIPS"/mid11.wav)
for g in 0 7 0 7; do
  taskset -c 0 "$quill" --model "$work/m.quill" --language en --live --json --profile --guesses $g "${clips[@]}" > "$work/live-$g" 2> "$work/profile-$g"
  echo "live, long clips, --guesses $g: $(grep -c '"at"' "$work/live-$g") early texts,$(grep 'the decoder' "$work/profile-$g"), CPU s: $(awk '/^  Decoder/ { s += $2 } /^  all/ { a = $2 } END { print s, "of", a }' "$work/profile-$g")"
done
cmp "$work/live-0" "$work/live-7" && echo "all early and final texts are the same"
QUILL_SPOIL=3 "$quill" --model "$work/m.quill" --language en --live --json --profile "${clips[@]}" > "$work/live-spoilt" 2> "$work/profile-spoilt"
echo "every third guess spoilt:$(grep 'the decoder' "$work/profile-spoilt")"
cmp "$work/live-0" "$work/live-spoilt" && echo "still the same"
