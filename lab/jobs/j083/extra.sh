# One live call at the speed of speech, with and without early words, for every version but the oldest.
set -e
if ! grep -q avx512_vnni /proc/cpuinfo; then
    echo "this CPU has no AVX-512 VNNI, nothing to compare"
    exit 0
fi
here=$(cd "$(dirname "$0")" && pwd)
# The last version differs from the one before only where the CPU has AMX.
last=v2
if grep -q amx_int8 /proc/cpuinfo; then last=v3; fi
versions=$(echo "$LAB_DIRS" | awk -v last="$last" 'NF == 2 && $1 != "base" && $1 <= last {print $1 "=" $2}')
for v in $versions; do
    echo "${v%%=*}: $("${v#*=}/target/release/examples/kernel_bench" "no such line" 1 | head -1)"
done
# shellcheck disable=SC2086
python3 "$here/live_cost.py" "$LAB_MODEL" "$LAB_CLIPS" 2 $versions
