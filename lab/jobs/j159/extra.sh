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
# The weights belong to root and may not be written, as in a container. The program runs as somebody else.
sudo chown root:root "$model" && sudo chmod 644 "$model"
[ ! -w "$model" ] || { echo "the file can still be written"; exit 1; }
curve() { sudo LIMIT_UID="$(id -u)" systemd-run --scope -q -p Delegate=yes python3 -I "$here/limit.py" "$@"; }
curve cold 0 "$clip" 2 "base@0=$base=$model" "new@0=$new=$model=--memory 40" "new@64=$new=$model=--memory 64" "new@52=$new=$model=--memory 52" "new@40=$new=$model=--memory 40"
curve warm 0 "$clip" 2 "base@0=$base=$model" "new@0=$new=$model=--memory 40"
sudo chown "$(id -u)" "$model"
python3 -I "$here/same.py"
