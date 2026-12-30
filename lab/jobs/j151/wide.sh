#!/bin/bash
# The last version against two references on a random model with the widths of the 2B model: the original code in f32, and the rounding model
# in 4 and 8 bits. Every step says whether it passed.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")
quill=$dir/target/release/quill tools=$dir/tools/quantize
bad=0
check() { echo "-- $1"; shift; "$@" || { echo "FAILED"; bad=1; }; }

python3 -m venv venv && . venv/bin/activate
pip install -q --extra-index-url https://download.pytorch.org/whl/cpu torch numpy safetensors soundfile transformers==5.27.1 2>&1 | tail -3
pip list 2>/dev/null | grep -iE '^(torch|numpy|transformers) '
mkdir small && cp "$LAB_MODEL"/* small/ 2>/dev/null
for f in tokenizer_config.json special_tokens_map.json generation_config.json chat_template.jinja; do
  [ -e small/$f ] || curl -sL --fail --retry 5 -o small/$f https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/$f || echo "no $f"
done
python3 "$here/make_wide.py" small wide || exit 1
clip=$(ls "$LAB_CLIPS"/fr_fr*.wav | head -1)
echo "ready after $SECONDS s"

check "original code" python3 "$here/reference.py" wide . "$clip" fr
export QUILL_ATTENTION=f32
check "the program, 32 bits" bash -c "'$quill' --model wide --bits 32 --language fr --json --trace ours.safetensors '$clip' > ours.json"
check "values, 32 bits" python3 "$here/compare.py" reference.safetensors ours.safetensors 1e-4
check "tokens, 32 bits" python3 "$here/compare.py" --tokens reference.json ours.json
echo "after $SECONDS s"

cat > plan.json <<'END'
[{"name": "four", "act": [8, 128], "rules": [[".*", [4, 128, true]]]}, {"name": "eight", "act": [8, 128], "rules": [[".*", [8, 32, "window"]]]}]
END
for mix in four eight; do
  check "$mix: portable file" python3 "$tools/convert.py" wide plan.json $mix $mix.quill
  check "$mix: rounding model" python3 "$here/simulate.py" "$tools" wide $mix.quill "$clip" fr $mix.safetensors | tee noise.txt
  limit=$(awk '/^NOISE/ {print 1.5 * $2}' noise.txt)
  check "$mix: packed" "$quill" --model $mix.quill --pack $mix.packed
  check "$mix: the program" bash -c "'$quill' --model $mix.packed --language fr --json --trace $mix-ours.safetensors '$clip' > $mix.json"
  check "$mix: values" python3 "$here/compare.py" $mix.safetensors $mix-ours.safetensors "$limit"
  check "$mix: first tokens" python3 "$here/compare.py" --tokens $mix.safetensors $mix.json 40
  # The same with more threads and with less memory, and live.
  "$quill" --model $mix.packed --language fr --json --threads 3 --small "$clip" > again.json
  check "$mix: first tokens, 3 threads" python3 "$here/compare.py" --tokens $mix.json again.json 40
  check "$mix: a live call" bash -c "'$quill' --model $mix.packed --language fr --live --json '$clip' | wc -l"
  echo "after $SECONDS s"
done
[ $bad = 0 ] && echo "WIDE: all passed" || echo "WIDE: something failed"
exit $bad
