# The same tokens with every limit, then what a hard limit of the system costs.
here=$(cd "$(dirname "$0")" && pwd)
python3 -I "$here/same.py"
code=$?
base=$(echo "$LAB_DIRS" | awk '$1 == "base" {print $2}')/target/release/quill
new=$(echo "$LAB_DIRS" | awk '$1 == "v1" {print $2}')/target/release/quill
clip=$(ls -S "$LAB_CLIPS"/*.wav | awk 'NR > 3' | while read -r f; do [ "$(stat -c %s "$f")" -lt 1000000 ] && echo "$f" && break; done)
model=$PWD/packed.quill
curve() { sudo systemd-run --scope -q -p Delegate=yes python3 -I "$here/limit.py" "$@"; }
curve cold 0,64,52,48 "$clip" 3 "base=$base=$model"
curve cold 64,52,48,44,40,36 "$clip" 3 "new=$new=$model=--memory {limit}"
curve warm 0 "$clip" 7 "base=$base=$model" "new=$new=$model" "new-40=$new=$model=--memory 40"
exit $code
