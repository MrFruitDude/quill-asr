# The two ways in turns, in one process.
grep -m1 "model name" /proc/cpuinfo
while read -r name folder; do
  [ "$name" = v3 ] && taskset -c 2 "$folder/target/release/examples/kernel_bench" 25
done <<< "$LAB_DIRS"
exit 0
