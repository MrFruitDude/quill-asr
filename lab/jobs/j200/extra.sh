# Live calls and the smallest limits with both sizes of the model, the changed program against the public one.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
old=$(awk '$1 == "base" {print $2}' <<< "$LAB_DIRS")/target/release/quill
new=$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS")/target/release/quill
. "$here/fetch_large.sh"
"$new" --model large --bits 4 --pack "$PWD/large.quill" || exit 1
rm large/model.safetensors
"$old" --model "$LAB_MODEL" --bits 4 --pack "$PWD/small.quill" || exit 1
echo "packed after $SECONDS s"
python3 -I "$here/live_both.py" "$old" "$new" "$(realpath "$LAB_CLIPS")" "$(dirname "$(realpath "$LAB_CLIPS")")/clips.json" "$PWD/small.quill" "$PWD/large.quill"
code=$?
echo "after $SECONDS s"
exit $code
