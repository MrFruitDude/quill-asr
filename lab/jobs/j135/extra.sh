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
long=$(find "$LAB_CLIPS" -name '*.wav' -printf '%s %p\n' | sort -n | tail -1 | cut -d' ' -f2-)
echo "long clip of $(($(stat -c %s "$long") / 32000)) s"
curve cold 0,128,96 "$long" 2 "base=$base=$model"
curve cold 128,112,96,80,72,64,56,52,48,44,40,36,32 "$long" 2 "new=$new=$model=--memory {limit}"
curve cold 36,32,28 "$clip" 1 "new=$new=$model=--memory {limit}"
