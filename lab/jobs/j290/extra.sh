# As somebody outside would do it: the README of tools/small from nothing, up to the 4-bit file, and its words beside plain rounding. No weights leave this machine.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
new=$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS"); [ -n "$new" ] || new=$(awk 'END {print $2}' <<< "$LAB_DIRS")
W=$PWD/work; mkdir -p "$W" "$W/tools"; cd "$W" || exit 2
bad=0; say() { [ "$1" = 0 ] && echo "$2" || { bad=1; echo "FOUND $2"; }; }
cd tools && patch -s -p3 < "$here/tools.patch" || exit 2
python3 -m venv "$W/v" && . "$W/v/bin/activate"
pip install -q torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu && pip install -q numpy==2.6.0 soundfile==0.14.0 soxr==1.2.0 pyarrow==27.0.0 huggingface_hub==2.9.0; say $? "packages after $SECONDS s, $(du -sm "$W/v" | cut -f1) MB, $(python3 --version)"
M=$W/model; mkdir -p "$M"; U=https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/resolve/276f8857aecf2667740567c73c83d681501eb534
for f in pretrained.pt model_config.json tokens.txt; do curl -fsSL --retry 3 -o "$M/$f" "$U/$f" || exit 2; done
timeout 400 python3 get_clips.py "$M/clips" > "$W/clips.out" 2>&1; say $? "clips after $SECONDS s: $(tail -1 "$W/clips.out" | cut -c1-200)"
/usr/bin/time -f '%M kB at most, %e s' timeout 1000 python3 fit.py "$M" "$M/clips/fit.jsonl" "$W/fit4.pt" --moments "$W/moments.pt" > "$W/fit.out" 2> "$W/fit.err"; say $? "fit after $SECONDS s: $(tail -1 "$W/fit.err")"
cut -c1-200 "$W/fit.out"; [ -s "$W/fit4.pt" ] || { tail -3 "$W/fit.err"; exit 1; }
python3 convert.py "$M" "$W/fit4.pt" "$W/q4.quill" --name fit4; say $? "converted after $SECONDS s"
Q=$new/target/release/quill; "$Q" --model "$W/q4.quill" --shrink "$W/q4.small"; echo "small file: $(stat -c %s "$W/q4.small") bytes"
python3 -I "$here/to_safetensors.py" "$M/pretrained.pt" "$M/model.safetensors"
"$Q" --model "$W/q4.small" --pack "$W/fitted" && "$Q" --model "$M" --bits 4 --pack "$W/plain" && "$Q" --model "$M" --bits 32 --pack "$W/exact"; say $? "packed after $SECONDS s"
mapfile -t clips < <(ls "$LAB_CLIPS"/*.wav | grep -E '/[0-9]+-[0-9]+-[0-9]+\.wav$')
for w in fitted plain exact; do "$Q" --model "$W/$w" --threads 4 --json "${clips[@]}" > "$W/$w.jsonl"; done
words() { jq -r .text "$1" | tr -s ' ' '\n'; }
for w in fitted plain; do echo "$w against 32 bits: $(diff <(words "$W/$w.jsonl") <(words "$W/exact.jsonl") | grep -c '^>') of $(words "$W/exact.jsonl" | wc -l) words other"; done
echo "$SECONDS s"; exit $bad
