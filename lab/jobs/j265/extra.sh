set -- strangers
# The small file: made-up files from strangers, the public weights there and back, and packing with little memory.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir() { awk -v v="$1" '$1 == v {print $2}' <<< "$LAB_DIRS"; }
old=$(dir v1) new=$(dir v2) bad=0
say() { [ "$1" = 0 ] || bad=1; [ "$1" = 0 ] && echo "$2" || echo "FOUND $2"; }
W=$PWD/work; mkdir -p "$W/h"; cd "$W" || exit 2
quill=$new/target/release/quill
cp "$quill" "$W/new-quill"; cp "$old/target/release/quill" "$W/old-quill"; quill=$W/new-quill
part=$1

if [ "$part" = strangers ]; then
  cd "$new" || exit 2
  patch -p1 < "$here/more.patch" > /dev/null || exit 2
  for how in --release ""; do
    HOSTILE=$W/h cargo test $how --locked --lib shrink -- --nocapture --test-threads 1 > "$W/t.txt" 2>&1; echo "unit tests ${how:-without --release}: $(grep '^test result' "$W/t.txt")"
    grep -A1 -E "^SAME|^ORDER|FAILED|panicked" "$W/t.txt" | sort -u | head -20
  done
  grep HOSTILE "$W/t.txt"
  cd "$W" || exit 2
  for f in h/*.quill; do
    for what in --restore --pack; do
      rm -f out.quill out.unfinished
      # 6 GB of address space and 60 s are plenty for files of at most a few MB; a file as large as 300 MB is too large an answer.
      ( ulimit -v 6000000; ulimit -f 300000; exec /usr/bin/time -f '%e s, %M KB' timeout 60 "$quill" --model "$f" $what out.quill ) > said.txt 2>&1; code=$?
      last=$(grep -v 'KB$\|^Command' said.txt | tail -1 | cut -c1-150); cost=$(grep 'KB$' said.txt | tail -1)
      ok=1; { [ $code = 1 ] || { [ $code = 0 ] && [[ $f == h/good* || $f == h/chain* ]]; }; } && ok=0
      say $ok "$(basename "$f") $what: exit $code, $cost: $last"
    done
  done
  cd "$new" || exit 2
  FUZZ=60000 cargo test --release --locked --lib many_made_up -- --nocapture > "$W/f.txt" 2>&1; code=$?
  say $code "$(grep '^FUZZ' "$W/f.txt" | tail -3 | tr '\n' ' ') exit $code $(grep -E 'memory allocation|overflowed|SIG' "$W/f.txt" | head -1 | cut -c1-160)"
fi

if [ "$part" = real ]; then
  url=https://huggingface.co/simonroetzer/quill-nano-4bit/resolve/main/nano-q4.quill
  curl -fsSL --retry 3 --max-time 400 -o plain.quill "$url" || { echo "no download"; exit 2; }
  echo "published file: $(stat -c %s plain.quill) bytes, $(sha256sum < plain.quill | cut -c1-16)"
  T() { /usr/bin/time -f '%U user %e wall %M KB' "$@" 2>&1 | tail -1; }
  echo "shrink: $(T "$quill" --model plain.quill --shrink small.quill)"; echo "small file: $(stat -c %s small.quill) bytes, $(sha256sum < small.quill | cut -c1-16)"
  echo "restore: $(T "$quill" --model small.quill --restore again.quill)"; cmp plain.quill again.quill; say $? "restored file is the same"; rm -f again.quill
  echo "pack from plain, main: $(T ./old-quill --model plain.quill --pack a.quill)"
  echo "pack from plain, new: $(T "$quill" --model plain.quill --pack b.quill)"
  echo "pack from small, new: $(T "$quill" --model small.quill --pack c.quill)"
  cmp a.quill b.quill; say $? "main and new pack the published file the same"; cmp a.quill c.quill; say $? "packed from the small file: the same"
  echo "packed file: $(sha256sum < a.quill | cut -c1-16)"; rm -f b.quill c.quill
  # A small file made from a packed one: must be refused, or work, also with a limit for the memory.
  "$quill" --model a.quill --shrink p.quill > said.txt 2>&1; code=$?; echo "shrinking a packed file: exit $code $(tail -1 said.txt | cut -c1-150)"
  clips=("$LAB_CLIPS"/*.wav); clips=("${clips[@]:0:12}")
  ./old-quill --model a.quill --json "${clips[@]}" > want.jsonl
  "$quill" --model small.quill --json "${clips[@]}" > got.jsonl; cmp want.jsonl got.jsonl; say $? "texts straight from the small file: the same"
  "$quill" --model a.quill --json "${clips[@]}" > got.jsonl; cmp want.jsonl got.jsonl; say $? "texts with the packed file of main: the same"
  if [ $code = 0 ]; then
    "$quill" --model p.quill --json "${clips[@]}" > got.jsonl 2> said.txt; c=$?; cmp -s want.jsonl got.jsonl; say $? "small file made from a packed one: exit $c, texts the same or not $(tail -1 said.txt | cut -c1-120)"
    "$quill" --model p.quill --memory 64 --json "${clips[@]}" > got.jsonl 2> said.txt; c=$?
    cmp -s want.jsonl got.jsonl || [ $c = 1 ]; say $? "the same with --memory 64: exit $c, $(wc -l < got.jsonl) lines $(tail -1 said.txt | cut -c1-150)"
  fi
  "$quill" --model small.quill --memory 64 "${clips[0]}" > /dev/null 2> said.txt; c=$?; [ $c = 1 ]; say $? "--memory with a small file: exit $c $(tail -1 said.txt | cut -c1-150)"
  ./old-quill --model small.quill "${clips[0]}" > /dev/null 2> said.txt; c=$?; [ $c = 1 ]; say $? "main with a small file: exit $c $(tail -1 said.txt | cut -c1-150)"
  # The least memory that packing needs, as a hard limit, from either file.
  for from in plain small; do
    for limit in 400 300 250 200 150 100 70 50; do
      sync; rm -f d.quill
      sudo systemd-run --scope -q --uid="$(id -u)" -p MemoryMax=${limit}M -p MemorySwapMax=0 -- "$quill" --model "$PWD/$from.quill" --pack "$PWD/d.quill" > /dev/null 2>&1; c=$?
      cmp -s a.quill d.quill && r="the same file" || r="no file"
      echo "packing from $from in $limit MB: exit $c, $r"; [ $c = 0 ] || break
    done
  done
  # Cut and damaged in ways that a download breaks.
  s=$(stat -c %s small.quill)
  for n in 0 7 8 23 24 1000 $((s / 2)) $((s - 1)); do head -c "$n" small.quill > x.quill; "$quill" --model x.quill --pack y.quill > said.txt 2>&1; c=$?; [ $c = 1 ]; say $? "cut at $n: exit $c $(tail -1 said.txt | cut -c1-110)"; done
  cp small.quill x.quill; printf 'x' | dd of=x.quill bs=1 seek=$((s / 3)) conv=notrunc 2> /dev/null; "$quill" --model x.quill --pack y.quill > said.txt 2>&1; c=$?; [ $c = 1 ]; say $? "one byte changed: exit $c $(tail -1 said.txt | cut -c1-110)"
  ls y.quill y.unfinished 2> /dev/null
fi
exit $bad
