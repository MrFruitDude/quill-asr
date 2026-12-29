#!/bin/bash
# Same bits? Compares every version with the first one, far beyond the unit tests:
#   guarded memory, all row counts, extreme values, registers, 1, 2 and 6 threads, and proof that the new code runs at all.
# One version has to bring tests/strict, examples/digest, tests/trap.py and tests/asmcheck.py; the others borrow them.
set -uo pipefail
work=$PWD
bad=0
note() { echo "FOUND: $*"; bad=1; }
own=$(while read -r _ dir; do [ -d "$dir/tests/strict" ] && echo "$dir"; done <<< "$LAB_DIRS" | head -1)
[ -n "$own" ] || { echo "no version has tests/strict"; exit 2; }
short=$(ls -S "$LAB_CLIPS"/*.wav | tail -1)
some=$(ls "$LAB_CLIPS"/*.wav | awk 'NR % 6 == 1' | head -12)
first= firstbin=
while read -r name dir; do
  [ -n "$name" ] || continue
  echo; echo "== $name, after $SECONDS s"
  cd "$dir" || exit 2
  if [ "$dir" != "$own" ]; then
    mkdir -p examples
    [ -d tests/strict ] || cp -R "$own/tests/strict" tests/
    [ -d examples/digest ] || cp -R "$own/examples/digest" examples/
  fi
  python3 -I "$own/tests/asmcheck.py" $(find src -name '*.rs' | xargs grep -l 'asm!') || note "$name: undeclared registers, see above"
  if ! cargo build --release --locked --example digest > "$work/build.txt" 2>&1; then tail -40 "$work/build.txt"; note "$name: the digest does not build"; continue; fi
  # The first version is only the measure for the others. It has passed all this before.
  if [ -n "$first" ]; then
    if ! cargo test --release --locked > "$work/test.txt" 2>&1; then
      grep -vE '^test .* ok$' "$work/test.txt" | tail -60; note "$name: unit tests or tests/strict"
      STRICT_SHOW=1 timeout 200 cargo test --release --locked --test strict -- --nocapture --test-threads=1 2>&1 | tail -5
    fi
    grep -E '^strict: |^test result' "$work/test.txt"
  fi
  for kernels in default avx2 avx2-lanes avx-vnni avx512-vnni neon neon-i8mm; do
    out=$LAB_OUT/digest-$name-$kernels.txt
    # Ask first: a name that this CPU or this version does not know falls back to the default, and the digest takes minutes.
    if [ "$kernels" != default ] && QUILL_KERNELS=$kernels timeout 60 target/release/examples/kernel_bench "no such line" 1 2>&1 | grep -q 'not available'; then continue; fi
    more=; [ "$kernels" = default ] && more=$LAB_MODEL
    if [ "$kernels" = default ]; then env -u QUILL_KERNELS target/release/examples/digest $more > "$out" 2> "$work/err.txt" || note "$name: digest: $(tail -3 "$work/err.txt")"
    else QUILL_KERNELS=$kernels target/release/examples/digest > "$out" 2> "$work/err.txt" || note "$name: digest $kernels: $(tail -3 "$work/err.txt")"
    fi
    if grep -q 'not available' "$work/err.txt"; then rm -f "$out"; continue; fi
    echo "digest $kernels: $(wc -l < "$out") lines, $(sha256sum < "$out" | cut -c1-16), $(tail -1 "$work/err.txt")"
    old=$LAB_OUT/digest-$first-$kernels.txt
    if [ -n "$first" ] && [ -f "$old" ]; then
      lines=$(diff "$old" "$out" | grep -c '^>')
      [ "$lines" = 0 ] || { note "$name: $lines lines of the digest differ with $kernels, such as"; diff "$old" "$out" | grep '^>' | sed 's/^> [0-9a-f]* //; s/ n=.*//; s/[0-9]* rows.*//' | sort | uniq -c | sort -rn | head -12; }
    fi
  done
  number=${name#v}; [ "$name" = base ] && number=0
  model=$work/$number.quill
  if [ -f "$model" ]; then
    # The first version needs one run: the others have to match it with 1 thread, and themselves with 2 and 6.
    counts=1; [ -n "$first" ] && counts="1 2 6"
    for threads in $counts; do
      target/release/quill --model "$model" --threads $threads --json $some > "$work/said-$name-$threads.txt" 2> "$work/err.txt" || note "$name: $threads threads: $(tail -2 "$work/err.txt")"
      cmp -s "$work/said-$name-1.txt" "$work/said-$name-$threads.txt" || note "$name: $threads threads give another text than 1"
      [ -z "$first" ] || cmp -s "$work/said-$first-1.txt" "$work/said-$name-$threads.txt" || note "$name: another text than $first with $threads threads"
    done
    echo "12 clips with $counts threads: done, after $SECONDS s"
    if [ "$(uname)" = Linux ] && [ -n "$first" ]; then
      python3 -I "$own/tests/trap.py" target/release/quill --function "${LAB_TRAP:-kernels::.*(matmul|attention|depthwise|gemm|kernel|code|jit|panel|tile)}" -- --model "$model" --language en "$short" | grep -v 'not reached'
    fi
  fi
  if [ -n "$first" ]; then python3 -I "$own/tests/trap.py" "$firstbin" target/release/quill | sed "s|$work/||" || note "$name: the same machine code as $first, so a comparison says nothing"
  else first=$name; firstbin=$dir/target/release/quill; fi
done <<< "$LAB_DIRS"
echo; [ $bad = 0 ] && echo "strict: nothing found" || echo "strict: something was found"
exit $bad
