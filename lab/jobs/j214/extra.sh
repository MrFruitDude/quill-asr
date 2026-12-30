# More unit tests for texts that run away: several at once, with little memory, after words that are settled already.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$(awk '$1 == "v1" {print $2}' <<< "$LAB_DIRS")" || exit 2
patch -p1 < "$here/more.patch" || exit 2
bad=0
for how in --release ""; do
  cargo test $how --locked --lib -- --nocapture > "$LAB_OUT/t.txt" 2>&1 || bad=1
  echo "== ${how:-without --release}"
  grep -E "MORE|ran away|^test result|panicked|FAILED|left|right" "$LAB_OUT/t.txt" | head -40
done
exit $bad
