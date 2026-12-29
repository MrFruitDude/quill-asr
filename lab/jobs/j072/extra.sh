# One live call at the speed of speech, with and without early words, for every version.
set -e
if ! grep -q avx512_vnni /proc/cpuinfo; then
    echo "this CPU has no AVX-512 VNNI, nothing to compare"
    exit 0
fi
here=$(cd "$(dirname "$0")" && pwd)
versions=$(echo "$LAB_DIRS" | awk 'NF == 2 {print $1 "=" $2}')
# shellcheck disable=SC2086
python3 "$here/live_cost.py" "$LAB_MODEL" "$LAB_CLIPS" 2 $versions
