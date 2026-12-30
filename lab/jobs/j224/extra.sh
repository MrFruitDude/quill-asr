# Tags for sounds and for the way something was said: do they keep their promises?
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
old=$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS")/target/release/quill
new=$(awk '$1 == "v2" {print $2}' <<< "$LAB_DIRS")/target/release/quill
"$old" --model "$LAB_MODEL" --bits 4 --pack "$PWD/m.packed"
(cd "$(awk '$1 == "v2" {print $2}' <<< "$LAB_DIRS")" && cargo test --locked --lib 2>&1 | grep -E "^test result|panicked at|FAILED" | head -20)
python3 -I "$here/tags.py" "$old" "$new" "$PWD/m.packed" "$LAB_CLIPS" odd broken
