set -- words
# The small model: unsafe threads under Miri and ThreadSanitizer, the same texts in every way to run it, memory, strange files and sounds.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir() { awk -v v="$1" '$1 == v {print $2}' <<< "$LAB_DIRS"; }
new=$(dir v2) bad=0
say() { [ "$1" = 0 ] || bad=1; [ "$1" = 0 ] && echo "$2" || echo "FOUND $2"; }
W=$PWD/work; mkdir -p "$W"; cd "$W" || exit 2
part=$1

if [ "$part" = threads ]; then
  cd "$new" && patch -p1 < "$here/more.patch" > /dev/null || exit 2
  for how in --release ""; do
    cargo test $how --locked --lib -- --nocapture --test-threads=1 team:: plain:: > "$W/t.txt" 2>&1; code=$?
    say $code "threads and curves ${how:-without --release}: $(grep '^test result' "$W/t.txt")"
    grep -E "FAILED" "$W/t.txt" | head -5; grep -o 'BITS .*' "$W/t.txt" > "$W/bits${how}.txt"
  done
  cmp -s "$W/bits--release.txt" "$W/bits.txt"; say $? "the curves have the same bits with and without --release"
  echo "$(wc -l < "$W/bits.txt") lines of bits"; diff "$W/bits--release.txt" "$W/bits.txt" | head -8
  echo "BITS of this machine: $(sha256sum < "$W/bits.txt" | cut -c1-16)"; grep -E "not finite" "$W/bits.txt" | grep -v " 0 not finite" | head -12
  # The thread team alone, in a crate of its own, so that Miri can run it.
  mkdir -p "$W/team/src"; cp src/team.rs "$W/team/src/lib.rs"
  printf '[package]\nname = "team"\nversion = "0.1.0"\nedition = "2024"\n' > "$W/team/Cargo.toml"
  rustup toolchain install nightly --profile minimal --component miri,rust-src > "$W/r.txt" 2>&1 || { tail -3 "$W/r.txt"; echo "no nightly"; }
  cd "$W/team" || exit 2
  for seeds in 0..12; do
    MIRIFLAGS="-Zmiri-many-seeds=$seeds -Zmiri-disable-isolation" timeout 500 cargo +nightly miri test -- borrowed plain_values end_at move_to a_failure > "$W/m.txt" 2>&1; code=$?
    say $code "Miri, seeds $seeds: exit $code, $(grep -c 'test result: ok' "$W/m.txt") runs without a fault"; grep -E "error|Undefined|data race|panicked" "$W/m.txt" | sort | uniq -c | head -5
  done
  t=$(rustc +nightly -vV | awk '/^host/ {print $2}')
  RUSTFLAGS=-Zsanitizer=thread timeout 400 setarch "$(uname -m)" -R cargo +nightly test --lib -Zbuild-std --target "$t" > "$W/s.txt" 2>&1; code=$?
  say $code "ThreadSanitizer: exit $code, $(grep '^test result' "$W/s.txt" | head -1), $(grep -c 'WARNING: ThreadSanitizer' "$W/s.txt") warnings"; grep -A6 "WARNING: ThreadSanitizer" "$W/s.txt" | head -14; [ $code = 0 ] || tail -4 "$W/s.txt"
  # Does the tool work here at all? A program without any code of ours.
  mkdir -p "$W/none/src"; echo '#[test] fn threads() { std::thread::spawn(|| 1).join().unwrap(); }' > "$W/none/src/lib.rs"; sed 's/"team"/"none"/' Cargo.toml > "$W/none/Cargo.toml"; cd "$W/none" || exit 2
  RUSTFLAGS=-Zsanitizer=thread timeout 200 setarch "$(uname -m)" -R cargo +nightly test --lib -Zbuild-std --target "$t" > "$W/s.txt" 2>&1; echo "ThreadSanitizer with an empty program: exit $? $(grep -o 'signal.*' "$W/s.txt" | head -1)"
  exit $bad
fi

# The public checkpoint, and from it a 4-bit file with plain rounding.
Q=$W/quill; cp "$new/target/release/quill" "$Q"
R=https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/resolve/276f8857aecf2667740567c73c83d681501eb534
mkdir -p model; for f in pretrained.pt model_config.json tokens.txt; do curl -fsSL --retry 3 --max-time 400 -o model/$f "$R/$f" || { echo "no download of $f"; exit 2; }; done
python3 -I "$here/to_safetensors.py" model/pretrained.pt model/model.safetensors && rm model/pretrained.pt
"$Q" --model model --bits 4 --pack s4 || exit 2
echo "packed: $(stat -c %s s4) bytes"
pcm() { for f in "$@"; do tail -c +45 "$f"; done; }
le() { printf "\\x$(printf %02x $(($1 & 255)))\\x$(printf %02x $(($1 >> 8 & 255)))\\x$(printf %02x $(($1 >> 16 & 255)))\\x$(printf %02x $(($1 >> 24 & 255)))"; }
wav() { local n; n=$(stat -c %s "$1"); { printf RIFF; le $((n + 36)); printf 'WAVEfmt '; le 16; printf '\x01\x00\x01\x00'; le 16000; le 32000; printf '\x02\x00\x10\x00data'; le "$n"; cat "$1"; } > "$2"; }
mapfile -t clips < <(ls "$LAB_CLIPS"/*.wav | grep -E '/[0-9]+-[0-9]+-[0-9]+\.wav$'); echo "${#clips[@]} English clips"
while [ "$(stat -c %s long.pcm 2> /dev/null || echo 0)" -lt 9600000 ]; do pcm "${clips[@]}" >> long.pcm; done
head -c 9600000 long.pcm > l && mv l long.pcm; wav long.pcm long.wav; head -c 1216000 long.pcm > p38.pcm; wav p38.pcm s38.wav
run() { "$Q" --model "${M:-s4}" --json "$@" 2> err.txt; }
peak() { /usr/bin/time -f %M -o rss.txt "$Q" --model s4 --json "$@" 2> err.txt; }
# Against the first texts: how many are equal, and the words that differ, of all.
same() { local n; n=$(wc -l < "$1"); echo "$(paste <(jq -r .text "$1") <(head -n "$n" "${2:-want.jsonl}" | jq -r .text) | awk -F'\t' '$1 == $2 {n++} END {printf "%d of %d texts equal", n, NR}'), $(diff <(jq -r .text "$1" | tr -s ' ' '\n') <(head -n "$n" "${2:-want.jsonl}" | jq -r .text | tr -s ' ' '\n') | grep -c '^>') of $(head -n "$n" "${2:-want.jsonl}" | jq -r .text | wc -w) words other"; }

if [ "$part" = same ]; then
  run "${clips[@]}" long.wav > want.jsonl; echo "$(wc -l < want.jsonl) texts, $(jq '.tokens | flatten | length' want.jsonl | paste -sd+ | bc) tokens"
  echo "texts of this machine: $(jq -r .text want.jsonl | sha256sum | cut -c1-16)"
  for t in 2 3 4 7 16; do run --threads $t "${clips[@]}" long.wav | cmp -s - want.jsonl; say $? "$t threads: the same texts and tokens"; done
  run long.wav "${clips[@]}" | jq -s -c 'sort_by(.file)[]' | cmp -s - <(jq -s -c 'sort_by(.file)[]' want.jsonl); say $? "in another order: the same"
  for i in 0 3 7; do run "${clips[$i]}"; done | cmp -s - <(for i in 0 3 7; do sed -n $((i + 1))p want.jsonl; done); say $? "clips alone: the same"
  for m in 36 40 48 60 72 200; do run --memory $m "${clips[@]}" long.wav | cmp -s - want.jsonl; say $? "--memory $m: the same $(tail -1 err.txt)"; done
  for b in 1 2 8 32 64; do run --beam $b "${clips[@]}" > b$b.jsonl; say $? "--beam $b: $(same b$b.jsonl) $(tail -1 err.txt)"; done
  for k in avx2 avx-vnni avx512-vnni avx512-amx scalar neon neon-i8mm; do
    QUILL_KERNELS=$k "$Q" --model model --bits 4 --pack k4 2> err.txt; c=$?; grep -q 'is not available here' err.txt && continue
    [ $c = 0 ] || { say 1 "$k cannot pack: $(tail -1 err.txt)"; continue; }
    [ $k = scalar ] && some=("${clips[@]:0:3}") || some=("${clips[@]}"); QUILL_KERNELS=$k M=k4 run --threads 4 "${some[@]}" > k.jsonl; say $? "kernels $k: $(same k.jsonl) $(tail -1 err.txt)"
  done
  for bits in 8 32; do "$Q" --model model --bits $bits --pack f$bits && M=f$bits run "${clips[@]}" > f$bits.jsonl; echo "$bits bits: $(same f$bits.jsonl)"; done
  echo "8 against 32 bits: $(same f8.jsonl f32.jsonl)"
  # Strange recordings.
  : > e.pcm; wav e.pcm empty.wav; head -c 2 long.pcm > e.pcm; wav e.pcm one.wav; head -c 16000 long.pcm > e.pcm; wav e.pcm half.wav; head -c 960000 long.pcm > e.pcm; wav e.pcm s30.wav
  head -c 960002 long.pcm > e.pcm; wav e.pcm s30-one.wav; head -c 1280000 /dev/zero > e.pcm; wav e.pcm silence.wav; head -c 960000 /dev/urandom > e.pcm; wav e.pcm noise.wav; { head -c 960000 /dev/zero; head -c 200000 long.pcm; } > e.pcm; wav e.pcm late.wav
  for f in empty one half s30 s30-one silence noise late; do
    timeout 60 "$Q" --model s4 --json $f.wav > a.txt 2> err.txt; a=$?; timeout 60 "$Q" --model s4 --json --threads 3 --memory 40 $f.wav > b.txt 2>> err.txt; b=$?
    [ $a = 0 ] && [ $b = 0 ] && cmp -s a.txt b.txt; say $? "$f: exit $a and $b, $(jq '.tokens | map(length) | tostring' a.txt) tokens $(tail -1 err.txt)"
  done
  # What this model cannot do has to be said.
  for o in "--language de" "--language en" "--clean" "--live" "--delivery" "--share 0.8" "--guesses 0" "--beam 0" "--beam 64" "--beam 65" "--beam 100000" "--beam 18446744073709551615" "--threads 0" "--memory 0"; do
    case $o in "--language en" | "--beam 64" | "--threads 0") want=0 ;; *) want=1 ;; esac
    timeout 60 "$Q" --model s4 $o "${clips[0]}" > a.txt 2> err.txt; c=$?; [ $c = $want ]; say $? "$o: exit $c $(tail -1 err.txt | cut -c1-140)"
  done
fi

if [ "$part" = words ]; then
  O=$W/old; cp "$(dir v1)/target/release/quill" "$O"
  for b in 1 4; do run --beam $b "${clips[@]}" long.wav | jq -c 'del(.words)' > n.jsonl; "$O" --model s4 --json --beam $b "${clips[@]}" long.wav 2> /dev/null | cmp -s - n.jsonl; say $? "beam $b: texts and tokens as before, $(wc -l < n.jsonl) recordings"; done
  "$Q" --model s4 "${clips[@]}" long.wav > n.txt 2> /dev/null; "$O" --model s4 "${clips[@]}" long.wav 2> /dev/null | cmp -s - n.txt; say $? "without --json: the same output as before"
  run "${clips[@]}" > one.jsonl; list='[.words[] | [.text, .start, .end]]'; jq -c "$list" one.jsonl > one.w
  order='map(select(((.words | map(.text) | join(" ")) != .text) or (. as $c | [range(.words | length)] | any(. as $i | $c.words[$i] as $w | $w.end < $w.start or $w.start < 0 or $w.end > $c.seconds + 0.006 or ($i > 0 and $c.words[$i - 1].end > $w.start + 1e-9))))) | length'
  # Silence or soft noise before the clip: every word has to move by exactly that much.
  for kind in zero noise; do for ms in 300 1000 2000 7000; do
    n=$((ms * 32)); : > l.w; moved=()
    for i in "${!clips[@]}"; do
      if [ $kind = zero ]; then head -c $n /dev/zero > e.pcm; else perl -e 'srand 7; print pack("s<", int(rand(41)) - 20) for 1 .. $ARGV[0] / 2' $n > e.pcm; fi
      pcm "${clips[$i]}" >> e.pcm; wav e.pcm "m$i.wav"; moved+=("m$i.wav")
    done
    run "${moved[@]}" > m.jsonl; [ "$(jq -s "$order" m.jsonl)" = 0 ]; say $? "$kind, $ms ms: in order, apart, within the sound, and the words are the text"
    jq -c --argjson s $((ms)) '[.[] | [.[0], .[1] + $s / 1000, .[2] + $s / 1000]]' one.w > want.w; jq -c "$list" m.jsonl > got.w
    perl "$here/shift.pl" "$kind, $ms ms before the clip" want.w got.w
  done; done
  # All clips in one recording, with 0, 0.5 and 2 s between them: cuts at 25 to 30 s, words after pauses.
  for gap in 0 500 2000; do
    : > e.pcm; : > want.part; at=0
    for i in "${!clips[@]}"; do
      sed -n "$((i + 1))p" one.w | jq -c --argjson s $at '.[] | [.[0], .[1] + $s / 32000, .[2] + $s / 32000]' | awk 'NR == 1 {sub(/\]$/, ",\"first after the gap\"]")} {print}' >> want.part
      pcm "${clips[$i]}" >> e.pcm; head -c $((gap * 32)) /dev/zero >> e.pcm; at=$(stat -c %s e.pcm)
    done
    wav e.pcm j.wav; jq -s -c . want.part > want.w; run j.wav > j.jsonl; jq -c "$list" j.jsonl > got.w
    [ "$(jq -s "$order" j.jsonl)" = 0 ]; say $? "joined, gap $gap ms: in order, apart, within the sound, $(jq '.tokens | length' j.jsonl) pieces, $(jq .seconds j.jsonl) s"
    perl "$here/shift.pl" "joined, gap $gap ms" want.w got.w
    for t in 3 8; do run --threads $t --memory 60 j.wav | cmp -s - j.jsonl; say $? "  the same with $t threads and --memory 60"; done
  done
  # Short and strange ones.
  for ms in 20 200 400 700 999 1001; do for i in 0 5 9; do pcm "${clips[$i]}" | head -c $((ms * 32)) > e.pcm; wav e.pcm "k$ms-$i.wav"; done; done
  : > e.pcm; wav e.pcm empty.wav; head -c 1280000 /dev/zero > e.pcm; wav e.pcm silence.wav; head -c 960000 /dev/urandom > e.pcm; wav e.pcm noise.wav
  run k*.wav empty.wav silence.wav noise.wav > k.jsonl; say $? "short and strange ones: $(wc -l < k.jsonl) lines"; [ "$(jq -s "$order" k.jsonl)" = 0 ]; say $? "  in order, apart, within the sound"
  echo "  words without any length: $(jq -s '[.[].words[] | select(.end == .start)] | length' k.jsonl) of $(jq -s '[.[].words[]] | length' k.jsonl), in the clips themselves $(jq -s '[.[].words[] | select(.end == .start)] | length' one.jsonl) of $(jq -s '[.[].words[]] | length' one.jsonl)"
  peak --memory 36 long.wav > /dev/null; r=$(($(cat rss.txt) / 1024)); [ $r -le 36 ]; say $? "5 minutes with 36: peak $r MiB"
fi

if [ "$part" = soft ]; then
  # Two speakers taking turns, every second clip softer by so many dB; and a click in the silence before a clip. NO is the build without the repair of the times.
  NO=$W/old; cp "$(dir v1)/target/release/quill" "$NO"; list='[.words[] | [.text, .start, .end]]'
  gain() { perl -e 'local $/; binmode STDIN; binmode STDOUT; my $g = 10 ** ($ARGV[0] / 20); print pack("s<*", map { my $x = $_ * $g; $x < 0 ? int($x - 0.5) : int($x + 0.5) } unpack("s<*", <STDIN>))' -- "$1"; }
  "$NO" --model s4 --json "${clips[@]}" 2> /dev/null > one.jsonl; jq -c "$list" one.jsonl > one.w
  for db in 0 -10 -15 -20 -25 -30; do
    : > e.pcm; : > want.part
    for i in "${!clips[@]}"; do
      at=$(stat -c %s e.pcm); k=loud; [ $((i % 2)) = 0 ] || k=soft
      sed -n "$((i + 1))p" one.w | jq -c --argjson s "$at" --arg k "$k" '.[1:][] | [.[0], .[1] + $s / 32000, .[2] + $s / 32000, $k]' >> want.part
      if [ $k = soft ]; then pcm "${clips[$i]}" | gain $db; else pcm "${clips[$i]}"; fi >> e.pcm; head -c 16000 /dev/zero >> e.pcm
    done
    wav e.pcm j.wav; jq -s -c . want.part > want.w
    for p in old quill; do "$W/$p" --model s4 --json j.wav 2> /dev/null | jq -c "$list" > got.w; [ $p = old ] && n=before || n=repaired; perl "$here/shift.pl" "every second clip $db dB, $n (first word of each clip left out)" want.w got.w | grep -v ", end"; done
  done
  for ms in 10 50 200; do for at in 500 3000; do
    moved=()
    for i in "${!clips[@]}"; do
      perl -e 'my ($at, $ms) = @ARGV; srand 5; print pack("s<", $_ >= $at * 16 && $_ < ($at + $ms) * 16 ? int(rand(16000)) - 8000 : int(rand(11)) - 5) for 0 .. 5000 * 16 - 1' $at $ms > e.pcm
      pcm "${clips[$i]}" >> e.pcm; wav e.pcm "m$i.wav"; moved+=("m$i.wav")
    done
    jq -c '[.[] | [.[0], .[1] + 5, .[2] + 5]]' one.w > want.w
    "$Q" --model s4 --json "${moved[@]}" 2> /dev/null | jq -c "$list" > got.w; perl "$here/shift.pl" "a click of $ms ms at $at ms in 5 s of quiet" want.w got.w | grep -v ", end"
  done; done
fi

if [ "$part" = pace ]; then
  old=$W/old; cp "$(dir v1)/target/release/quill" "$old"
  for t in 1 4; do for f in s38 long; do
    [ $f = s38 ] && files=(s38.wav s38.wav s38.wav s38.wav) || files=(long.wav); : > r.txt
    for i in $(seq 12); do for p in old quill old; do /usr/bin/time -f '%U %S %e' -o one.txt "$W/$p" --model s4 --json --threads $t "${files[@]}" > $p.jsonl 2> err.txt; echo "$p $(tail -1 one.txt)" >> r.txt; done; done
    cmp -s old.jsonl quill.jsonl; say $? "$f, $t threads: the same texts and tokens"
    awk -v name="$f, $t threads" 'function sort(v,  i, j, x) {for (i = 2; i <= n; i++) {x = v[i]; for (j = i - 1; j > 0 && v[j] > x; j--) v[j + 1] = v[j]; v[j + 1] = x}} {c = $2 + $3} NR % 3 == 1 {a = c; wa = $4} NR % 3 == 2 {b = c; wb = $4} NR % 3 == 0 {n++; r[n] = 2 * b / (a + c); s[n] = c / a; w[n] = 2 * wb / (wa + $4); sum += a} END {sort(r); sort(s); sort(w); printf "%s: CPU time new against old %.4f (half %.4f to %.4f), old against itself %.4f, on the clock %.4f; old %.2f s\n", name, (r[6] + r[7]) / 2, r[3], r[10], (s[6] + s[7]) / 2, (w[6] + w[7]) / 2, sum / n}' r.txt
  done; done
fi

if [ "$part" = memory ]; then
  run long.wav > want.jsonl; run s38.wav > want38.jsonl
  echo "$(grep -m1 'model name\|CPU part' /proc/cpuinfo), $(nproc) CPUs"
  for t in 1 2 4 8 16 32; do
    peak --threads $t long.wav > a.jsonl; a=$(cat rss.txt); peak --threads $t s38.wav > /dev/null
    least=$("$Q" --model s4 --threads $t --memory 1 s38.wav 2>&1 | grep -o 'at least [0-9]*' | grep -o '[0-9]*')
    echo "$t threads: without a limit $((a / 1024)) MiB for 5 minutes, $(($(cat rss.txt) / 1024)) for 38 s; names $least MiB as the least"
    for m in $least $((least + 4)) 60 72 80; do
      [ "$m" -ge "$least" ] || continue
      peak --threads $t --memory $m long.wav > a.jsonl; r=$(($(cat rss.txt) / 1024))
      [ $r -le $m ] && cmp -s a.jsonl want.jsonl; say $? "  --memory $m: peak $r MiB, $(cmp -s a.jsonl want.jsonl && echo same text || echo OTHER TEXT)"
    done
    for m in $least; do
      sync; dd of=s4 oflag=nocache conv=notrunc,fdatasync count=0 2> /dev/null
      sudo systemd-run --scope -q --uid="$(id -u)" -p MemoryMax=${m}M -p MemorySwapMax=0 -- "$Q" --model "$W/s4" --json --threads $t --memory $m long.wav > a.jsonl 2> err.txt; c=$?
      [ $c = 0 ] && cmp -s a.jsonl want.jsonl; say $? "  hard limit of $m MiB: exit $c $(tail -1 err.txt | cut -c1-120)"
    done
  done
  peak --memory 36 "${clips[@]}" long.wav "${clips[@]}" > /dev/null; r=$(($(cat rss.txt) / 1024)); [ $r -le 36 ]; say $? "short and long ones in one run with 36: peak $r MiB"
  for b in 1 16 64; do peak --beam $b --memory 36 long.wav > /dev/null; r=$(($(cat rss.txt) / 1024)); [ $r -le 36 ]; say $? "--beam $b with 36: peak $r MiB"; done
  head -c 9600000 /dev/urandom > e.pcm; wav e.pcm noise.wav; peak --memory 36 noise.wav > a.jsonl; r=$(($(cat rss.txt) / 1024)); [ $r -le 36 ]; say $? "5 minutes of noise with 36: peak $r MiB, $(jq '.tokens | flatten | length' a.jsonl) tokens"
fi

if [ "$part" = files ]; then
  # The header of the packed file with other settings. Everything else stays.
  n=$(od -An -t u8 -j 8 -N 8 s4 | tr -d ' '); tail -c +17 s4 | head -c "$n" > head.json
  other() { # NAME JQ-FILTER
    jq -c "$2" head.json > h.json; local m; m=$(stat -c %s h.json); cp s4 x.quill
    { printf 'QUILL\0\0\001'; le "$m"; le 0; cat h.json; } | dd of=x.quill conv=notrunc 2> /dev/null
    ( ulimit -v 8000000; timeout 60 "$Q" --model x.quill "${clips[0]}" ) > a.txt 2> err.txt; c=$?
    [ $c = 1 ] || { [ $c = 0 ] && [ "$1" = unchanged ]; }; say $? "$1: exit $c $(grep -v '^note' err.txt | tail -1 | cut -c1-150)"
  }
  a=.config.model_args
  other unchanged .
  for f in feature_dim decoder_dim joiner_dim vocab_size; do for v in 0 1 7 100000000000 18446744073709551615; do other "$f $v" "$a.$f = $v"; done; done
  other "heads that wrap" "$a.num_heads |= (split(\",\") | .[0] = \"4611686018427387908\" | join(\",\"))"
  other "one head less" "$a.num_heads |= (split(\",\") | .[0] = \"1\" | join(\",\"))"
  other "a step of 10^12" "$a.downsampling_factor |= (split(\",\") | .[1] = \"1000000000000\" | join(\",\"))"
  other "steps of 3" "$a.downsampling_factor |= (split(\",\") | .[1] = \"3\" | join(\",\"))"
  other "10^12 layers" "$a.num_encoder_layers |= (split(\",\") | .[1] = \"1000000000000\" | join(\",\"))"
  other "a kernel of 1" "$a.cnn_module_kernel |= (split(\",\") | .[0] = \"1\" | join(\",\"))"
  other "no settings" ".config = {}"
  other "another kind" ".config.model_type = \"x\""
  other "no words" ".tensors[\"vocab.ends\"].length = 0 | .tensors[\"vocab.text\"].length = 0"
  other "a vector that starts between two numbers" ".tensors[\"down\"].offset += 1"
  other "a matrix with other rows" ".tensors[\"dec.embedding\"].rows += 1"
  s=$(stat -c %s s4); for k in 8 100 600000 $((s / 2)); do head -c "$k" s4 > x.quill; "$Q" --model x.quill "${clips[0]}" > a.txt 2> err.txt; c=$?; [ $c = 1 ]; say $? "cut at $k: exit $c $(tail -1 err.txt | cut -c1-120)"; done
fi
exit $bad
