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
for f in "$clip" "$long"; do
  b=("base@0=$base=$model")
  for l in 64 52 48 40 32; do b+=("one@$l=$new=$model=--memory $l"); done
  for l in 64 56 50 44; do b+=("four@$l=$new=$model=--threads 4 --memory $l"); done
  curve cold 0 "$f" 2 "${b[@]}"
done
