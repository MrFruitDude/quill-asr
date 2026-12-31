# The published weights of the larger model: made smaller and back, byte for byte, with time and memory of both directions.
set -uo pipefail
bad=0
say() { [ "$1" = 0 ] && echo "$2" || { bad=1; echo "FOUND $2: NO"; }; }
W=$PWD/work; mkdir -p "$W"; cd "$W" || exit 2
git clone -q https://github.com/MrFruitDude/quill-asr quill && cd quill && git checkout -q 261c99f || exit 2
cargo build --release --locked 2>&1 | tail -1
cp target/release/quill "$W/q" || exit 2
cd "$W" || exit 2
grep -m1 -E 'model name' /proc/cpuinfo; nproc; df -h . | tail -1
sum() { sha256sum < "$1" | cut -c1-64; }
T() { /usr/bin/time -f '%U s user, %e s in all, peak %M KB' "$@" 2>&1 | tail -1; }
url=https://huggingface.co/simonroetzer/quill-large-4bit/resolve/main/large-q4.quill
curl -fsSL --retry 3 --max-time 600 -o plain.quill "$url" || { echo "no download"; exit 2; }
echo "published file: $(stat -c %s plain.quill) bytes, $(sum plain.quill)"
echo "smaller: $(T ./q --model plain.quill --shrink small.quill)"
echo "small file: $(stat -c %s small.quill) bytes, $(sum small.quill)"
echo "back: $(T ./q --model small.quill --restore again.quill)"
cmp plain.quill again.quill; say $? "the restored file is the same, byte for byte"; rm -f again.quill
echo "packed from the plain file: $(T ./q --model plain.quill --pack a.quill)"; a=$(sum a.quill); rm -f a.quill
echo "packed from the small file: $(T ./q --model small.quill --pack b.quill)"; b=$(sum b.quill); rm -f b.quill
echo "packed file: $a"; [ "$a" = "$b" ]; say $? "packed from the small file: the same"
exit $bad
