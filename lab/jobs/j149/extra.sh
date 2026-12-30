#!/bin/bash
# Live calls with the 2B model in 4 bits: are the final texts as close to those of finished recordings as with the small model, and what does a
# call cost? Then the speed of the final state, before and after, with the 2B model.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
quill=$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS")/target/release/quill
. "$here/fetch_large.sh"
"$quill" --model large --bits 4 --pack large.quill || exit 1
rm large/model.safetensors
"$quill" --model "$LAB_MODEL" --bits 4 --pack small.quill || exit 1
echo "packed after $SECONDS s"
c="$LAB_CLIPS"
for model in small large; do
  for clip in long25 long75; do
    for early in off 1.92; do
      echo "$model, $clip, early words $early:"
      python3 "$here/measure.py" out.txt taskset -c 2 "$quill" --model $model.quill --language en --live --json --early $early --profile "$c/$clip.wav" 2>&1 | grep -E 'resident|call held|times real'
    done
  done
done
echo "after $SECONDS s"
bad=0
python3 "$here/live_check.py" "$quill" "$c" "$(dirname "$LAB_CLIPS")/clips.json" small=small.quill large=large.quill || bad=1
echo "after $SECONDS s"
for clip in long25 long75; do
  python3 "$here/measure.py" out.txt "$quill" --model large.quill --language en "$c/$clip.wav"
done
exit $bad
