# Sounds in live calls: do they keep their promises?
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
old=$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS")/target/release/quill
new=$(awk '$1 == "v2" {print $2}' <<< "$LAB_DIRS")/target/release/quill
"$old" --model "$LAB_MODEL" --bits 4 --pack "$PWD/m.packed"
python3 -I "$here/live_sounds.py" "$old" "$new" "$PWD/m.packed" "$LAB_CLIPS" cost rounds=14 span=30
