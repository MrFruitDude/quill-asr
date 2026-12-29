#!/bin/bash
# For a change that should not touch the program: is the machine code of the release build of the last two versions the same? Then all tests of the
# last version without --release (debug.sh). The versions are the lab's: the one before the change, then the one with it.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
bad=0
mapfile -t dirs < <(awk 'NF == 2 {print $2}' <<< "$LAB_DIRS" | tail -2)
code() { objcopy -O binary --only-section=.text "$1/target/release/quill" "$LAB_OUT/$2.text" && sha256sum < "$LAB_OUT/$2.text" | cut -c1-16; }
a=$(code "${dirs[0]}" before) || bad=1
b=$(code "${dirs[1]}" after) || bad=1
echo "machine code of the release program: before $a, after $b, $(stat -c %s "$LAB_OUT/before.text") and $(stat -c %s "$LAB_OUT/after.text") bytes"
if [ -n "$a" ] && [ "$a" = "$b" ]; then echo "THE SAME CODE: nothing changes for users"
else echo "FOUND: the code differs, so the strict check is needed"; bad=1; fi
bash "$here/debug.sh" || bad=1
exit $bad
