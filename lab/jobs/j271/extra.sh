# How large the program is, as built and without its symbols.
while read -r name dir; do
  p=$dir/target/release/quill; [ -f "$p" ] || continue
  cp "$p" s; strip s; echo "$name: $(stat -c %s "$p") bytes, stripped $(stat -c %s s), code $(size s | awk 'NR == 2 {print $1}')"
done <<< "$LAB_DIRS"
