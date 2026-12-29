# What a hard limit of the system costs: CPU, wall time and disk reads.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=$(echo "$LAB_DIRS" | awk '$1 == "base" {print $2}')/target/release/quill
new=$(echo "$LAB_DIRS" | awk '$1 == "v1" {print $2}')/target/release/quill
"$base" --model "$LAB_MODEL" --bits 4 --pack packed.quill
model=$PWD/packed.quill
# The longest clip of less than 1 MB, about 30 s.
clip=$(find "$LAB_CLIPS" -name '*.wav' -size -1000k -printf '%s %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
echo "clip of $(($(stat -c %s "$clip") / 32000)) s"
curve() { sudo systemd-run --scope -q -p Delegate=yes python3 -I "$here/limit.py" "$@"; }
curve cold 0,64 "$clip" 4 "base=$base=$model"
curve cold 64,56,54,52,51,50,48,46,44,42,40,36 "$clip" 3 "new=$new=$model=--memory {limit}"
curve warm 0 "$clip" 7 "base=$base=$model" "new=$new=$model" "new-64=$new=$model=--memory 64" "new-40=$new=$model=--memory 40"
long=$(find "$LAB_CLIPS" -name '*.wav' -printf '%s %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
echo "long clip of $(($(stat -c %s "$long") / 32000)) s"
curve cold 0,64 "$long" 2 "base=$base=$model"
curve cold 128,64,52,40 "$long" 1 "new=$new=$model=--memory {limit}"
