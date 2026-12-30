#!/bin/bash
# The random wide model against its references, then all tests without --release.
here=$(cd "$(dirname "$0")" && pwd)
bad=0
bash "$here/wide.sh" || bad=1
cd "$(awk 'NF == 2 {d = $2} END {print d}' <<< "$LAB_DIRS")" || exit 2
echo "== tests without --release"
cargo test --locked --no-fail-fast 2>&1 | grep -E '^test result|^error|panicked|overflow|FAILED'
[ "${PIPESTATUS[0]}" = 0 ] && echo "debug tests: passed" || { echo "debug tests: FAILED"; bad=1; }
exit $bad
