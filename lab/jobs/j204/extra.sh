set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
python3 -I "$here/same.py"
new=$(echo "$LAB_DIRS" | awk '$1 == "v1" {print $2}')/target/release/quill
clip=$(find "$LAB_CLIPS" -name '*.wav' -size -400k | head -1)
refused() { if "$new" --model packed.quill "$@" "$clip" > /dev/null 2> said.txt; then echo "FAILED: accepted $*"; exit 1; else echo "refused $*: $(head -c 200 said.txt)"; fi; }
refused --memory 31
refused --memory 43 --threads 2
refused --memory 43 --threads 16
refused --memory 64 --live
for a in "32" "44 --threads 2" "44 --threads 16"; do "$new" --model packed.quill --memory $a "$clip" > /dev/null; echo "accepted --memory $a"; done
python3 -I "$here/place.py"
