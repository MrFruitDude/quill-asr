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
curve cold 64,56,52,50,48,44,40 "$clip" 3 "new=$new=$model=--memory {limit}" "new+1=$new=$model=--memory {limit+1}" "new+2=$new=$model=--memory {limit+2}"
