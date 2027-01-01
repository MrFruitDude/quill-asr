# Quill

Speech to text on a plain CPU, written in Rust. Quill runs the open model [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M parameters, 14 languages) with little processor time and memory, for finished recordings and for live calls.

No GPU, Python, BLAS or ONNX Runtime is needed to run it. The inner loops are Rust and a little assembly for AVX2, AVX-512 with VNNI and AMX (Intel, AMD) and NEON (ARM, Apple). The program takes the fastest set that was measured on the CPU it finds.

**4-bit weights on Hugging Face** · [Nano (456M, 229 MB)](https://huggingface.co/simonroetzer/quill-nano-4bit) · [Large (2B, 1.11 GB)](https://huggingface.co/simonroetzer/quill-large-4bit) · [Try it](#try-it)

**Early work.** Quill has been tested on Linux (x86-64 and ARM) and macOS with Apple silicon. Windows is untested. Build from source for now. Options and file formats can still change.

Quill is an independent project. It is not made or endorsed by Cohere.

## Where it stands

Our own measurements, one thread, 4-bit weights.

| 25 s recording | Speed, times real time | Peak memory, model included |
|---|---:|---:|
| Intel i5-8400 (AVX2, 2017) | 19.5 | 249 MB |
| Apple M1 | 27.1 | 244 MB |

Speed is seconds of audio per second of processor time, the median of three rounds on Intel and six on the M1. Only 12 to 14 MB of the memory belongs to one process. The rest is the weights file, which several processes share.

**Servers.** 36 s of speech on GitHub's virtual machines, one thread, 4-bit weights. These are other recordings and machines than above, so compare only within this table. The program picks the instructions by itself.

| Server CPU | Instructions | Speed, times real time | The same with AVX2 |
|---|---|---:|---:|
| AMD Zen 5 (EPYC 9V45) | AVX-512 VNNI | 60 to 62 | 32 |
| Intel Granite Rapids (Xeon 6975P) | AMX | 52 | 23 |
| Intel Emerald Rapids (Xeon 8573C) | AVX-512 VNNI | 39 | 21 |
| AMD Zen 4 (EPYC 9V74) | AVX-512 VNNI | 30 | 24 |
| AMD Zen 3 (EPYC 7763) | AVX2 | 21 | 21 |
| ARM Neoverse N2, V3 | `smmla` | 19 to 20 | |

A weights file is packed for one kind of instructions. If it was packed for another one, the program says so.

**Accuracy.** Two tests on public clips that nobody had used before, in English, French and Spanish, one run each on an Apple M1. Word error in %:

| | Clips | Original, full precision | 4-bit weights | Difference in points (95% range) |
|---|---:|---:|---:|---:|
| First test: meetings, calls, speeches, read sentences | 1,090 | 4.87 | 4.78 | -0.09 (-0.24 to +0.06) |
| Second test: more than half of the words from meetings, partly with one microphone on the table | 1,482 | 7.00 | 7.17 | +0.17 (+0.01 to +0.35) |
| **Both, almost four hours** | 2,572 | 5.94 | 5.98 | **+0.04 (-0.07 to +0.16)** |
| Only the meetings in both | 1,469 | 7.98 | 8.16 | +0.18 (-0.06 to +0.43) |

So 4 bits cost little in all, and probably a little more in meetings. The current version was not run on these clips. It wrote the same words as the tested ones on all other recordings we compared.

**Scorecard.** The original model and four open programs that run it on a CPU, all measured by us at the end of December 2026 with one thread. Quill uses 4-bit weights, the other four 8-bit ones, the original full precision in Python. Word error is over both tests above, speed is times real time, bold is the best program of a row (the original is the yardstick). An empty cell means that it was not measured or does not run there.

| | Quill | ct2n | CrispASR | transcribe.cpp | sherpa-onnx | Original |
|---|---:|---:|---:|---:|---:|---:|
| Word error, all 2,572 clips, % | 5.98 | 5.93 | 5.94 | **5.92** | | 5.94 |
| Meetings | 8.16 | 7.95 | 7.99 | **7.93** | | 7.98 |
| Company calls | **8.11** | 8.25 | 8.26 | 8.24 | | 8.27 |
| Read speech and talks | 2.83 | 2.81 | **2.79** | 2.81 | | 2.81 |
| French and Spanish | 4.72 | 4.67 | **4.61** | 4.63 | | 4.63 |
| Speed on the i5-8400, 1 s | **14.4** | | 4.9 | 3.2 | 3.9 | 2.4 |
| 25 s | **19.5** | | 7.0 | 4.7 | 6.4 | 5.7 |
| 5 minutes | **21.2** | | 7.6 | 4.6 | 2.5 | 5.8 |
| Speed on the M1, 1 s | **23.1** | 18.7 | 12.4 | 8.0 | | |
| 25 s | **27.1** | 24.1 | 14.7 | 9.2 | | |
| 5 minutes | **27.3** | 24.0 | 15.0 | 9.1 | | |
| Peak memory on the i5-8400, 25 s, MB | **249** | | 756 | 694 | 1,559 | 3,347 |
| On the M1 | **244** | 1,734 | 939 | 725 | | |

In accuracy all five are about level: the differences over all clips are within chance. The other programs do things that Quill does not, such as more models and systems.

**Live calls.** On the same clips with a short pause around each one, the final texts have 6.56% word error, the original 6.46% on the same sound (+0.10, -0.05 to +0.25). Pauses make the original worse too. While somebody speaks, a call takes 15.6% of an i5-8400 core with early words and 8.0% without. On servers a call with early words takes about 7% of a core on Granite Rapids, 11% on Emerald Rapids and 12% on Zen 4. A word first appears after about 1.2 s in the middle.

**Little memory.** With `--memory` the weights are read from the disk while they are needed. A 25 s recording then runs in 64 MiB, everything included, with the same words. On the i5-8400 that takes no more processor time than starting with a cold file does without the option; five minutes of speech take about 10% more.

**The larger model.** Quill also runs [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) with 2 billion parameters. In 4 bits, on one thread and a 25 s recording:

| | Speed, times real time |
|---|---:|
| Intel i5-8400 | 4.5 |
| Apple M1 | 6.0 |
| Intel Granite Rapids, AMD Zen 5 | 14 to 15 |
| ARM Neoverse N2, V3 | 4.4 to 4.7 |

It needs about 1.15 GB of memory, or 100 MiB with `--memory 100`, again with the same words. A live call takes 25 to 28% of a core on Granite Rapids and 73% on the i5-8400.

Word error in % on the five English sets of the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard) that anybody can load without an agreement with their owners, 11,876 clips, with the leaderboard's own scoring, measured by us:

| | AMI | Earnings-22 | URGENT24 | Monsoon | VoxPopuli | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Quill, the larger model in 4 bits | 6.59 | 4.23 | 6.90 | 2.71 | 1.38 | **4.36** |
| Its original in Python | 6.54 | 4.24 | 6.70 | 2.75 | 1.32 | 4.31 |
| Quill, Nano in 4 bits | 7.81 | 5.07 | 9.03 | 2.93 | 1.57 | **5.28** |
| Its original in Python | 7.91 | 5.02 | 8.78 | 2.87 | 1.60 | 5.24 |
| *Published:* ElevenLabs Scribe v2, measured by the leaderboard | 8.20 | 4.80 | 9.20 | 3.32 | 1.41 | 5.39 |
| *Published:* ElevenLabs Scribe v3, measured by [Cohere](https://huggingface.co/CohereLabs/cohere-transcribe-2.0), a competitor | 9.29 | 4.30 | 9.18 | 3.25 | 1.28 | 5.46 |

On these five sets the larger model in 4 bits makes fewer errors on average than both published results. When our clips are drawn again, 95% of its means lie between 3.98 and 4.77. Nano (4.85 to 5.71) is level with them. This does not hold for every set: Scribe v3 is ahead on VoxPopuli and level on Earnings-22. It does not hold for everything else either. On long, uncut recordings the leaderboard has Scribe v2 ahead of the original of our larger model (8.45 against 9.00), and we have measured neither those nor other languages there. The two published rows were read on 30 December 2026. They are other people's measurements, not ours.

So 4 bits cost about 0.05 points. The leaderboard's mean over all its sets is another number and cannot be compared with this one. The benchmarks use [fitted 4-bit weights](tools/quantize/README.md). Running `--bits 4` on the original model uses plain rounding.

## A much smaller English model

Quill also runs [SpeedASR-v1-65M](https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M), an English model with 65 million weights by other makers (Apache 2.0). They do not say what it was trained on, only that the test sets were left out. In 4 bits its file is 36 MB, or 32 MB with `--shrink`. On the five sets above it makes **7.41%** word errors with our fitted 4-bit weights, measured with this program: 0.12 points more than the original on average, with a 95% range up to 0.22. It hears whole recordings, not live calls, and writes English only. `--beam 4` follows four texts at once and is the default. With `--json` every word comes with its start and end. In 300 short clips from meetings that nothing was fitted on, a start is 0.08 s off in the middle, 91% are within 0.2 s and 0.5% more than 1 s off, against the times that a program for aligning found for a text written by people. For Nano it is 0.04 s, 90% and 0.6%. **The first word after a pause is the weak spot.** The model itself puts it far too early, often at the very beginning of the pause, so Quill moves it to where it hears speech begin. A noise in the room can be taken for speech. After a pause of 1.5 s with the sound of a real room a fifth to a third of the first words start more than half a second off, after 5 s about half, and after typing or soft music about half or more. After 3 s of silence it is 1 to 8%. If only the background gets a little louder before the speech, it is about one in eight. Of all later words 96 to 99% stay within 0.2 s of their place. Ends are a rougher guess, above all before a pause.

The fitted file is not published yet. `--bits 4` rounds the original plainly and gives somewhat different texts.

## Try it

You need Rust 1.98 or newer, Git, curl and FFmpeg. Choose `nano` for speed or `large` for higher accuracy. Pack the weights once per machine.

```sh
git clone https://github.com/MrFruitDude/quill-asr && cd quill-asr
cargo build --release

model=nano  # or large
curl -fL "https://huggingface.co/simonroetzer/quill-${model}-4bit/resolve/main/${model}-q4.quill" -o "${model}-q4.quill"
./target/release/quill --model "${model}-q4.quill" --pack "${model}-local.quill"

ffmpeg -v error -i recording.mp3 -ar 16000 -ac 1 recording.wav
./target/release/quill --model "${model}-local.quill" --language en recording.wav
```

If you set `RUSTFLAGS` or use Quill as a library in another project, add `-C llvm-args=-align-loops=32` to your own flags, because the [setting in this folder](.cargo/config.toml) does not apply there and some ARM servers can then be up to 1.6% slower.

<details>
<summary>Build 8-bit Nano weights from Cohere's original model</summary>

```sh
mkdir -p model
for f in config.json processor_config.json tokenizer.json model.safetensors; do
  curl -L --fail -o model/$f https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/resolve/main/$f
done

# Once per machine: a file with 8-bit weights that loads at once
./target/release/quill --model model --bits 8 --pack nano-8bit.quill

# ffmpeg turns any recording into the format Quill reads
ffmpeg -v error -i recording.mp3 -ar 16000 -ac 1 recording.wav
./target/release/quill --model nano-8bit.quill --language en recording.wav
```

</details>

Useful options:

| Option | |
|---|---|
| `--language en` | one of `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto` |
| `--clean` | leaves out hesitations and repetitions |
| `--threads 4` | faster, at the price of more processor time in total |
| `--memory 64` | runs in about 64 MiB, weights included, with the same words. They are read from the disk again for every recording, about 230 MB however short it is, so many short clips take much longer, and the file leaves the system's cache. Below about 55 (long recordings: 90) a part is read again for every word, and the disk decides how long it takes; on btrfs and squashfs that is slow. The Nano model needs at least 32, or 44 with several threads. Not for live calls |
| `--shrink FILE` | writes the portable model file about 12% smaller without changing one number, for keeping and sending. `--pack` and `--model` read it, `--restore FILE` turns it back. See [FORMAT.md](FORMAT.md) |
| `--sounds FILE`, `--delivery` | laughs, coughs and the way something was said, see below |
| `--json`, `--profile` | details per recording, processor time per part |
| `--live` | plays recordings as live calls. Without recordings it serves calls over standard input and output, see [src/serve.rs](src/serve.rs) |

Run `quill --help` for all of them.

## More than words

Quill can also say what else is to be heard. Both options are off unless asked for, and the words are the same with and without them.

- **`--sounds FILE`** (on trial, made for meetings) puts the tags `[laughs]` and `[coughs]` between the words, where they were heard. It needs a small second network, which [tools/sounds](tools/sounds/README.md) describes with its results: good for laughs in meetings like those it was trained on. In everyday conversations it finds as many, but 2.7 tags in 10 minutes are wrong, and at dinner parties 6 to 9. The file is in that folder: `--sounds tools/sounds/sounds.safetensors`. It works with Nano, not with the larger model. In live calls the sounds come as a list with `--json` or from the server: with the early words, in the pause after them and with the final text. In 11.7 hours of meetings nobody had trained on, played as live calls, it found 56% of the laughs that people had marked (59 to 61% in the finished recordings), with 1.4 to 1.7 wrong tags in 10 minutes. Half of the laughs it found were known 1.6 seconds after they began, nine in ten after 2.7. The other 44% never came. About 4% of what it said on the way was taken back later. That was measured with the file before this one, and nobody has measured the present one in live calls.
- **`--delivery`** (only finished recordings) measures how something was said, by rules and without training: loudness, pitch, speed, pauses and hesitations of every phrase, each against what was usual in the recording so far. Clear cases get a tag, such as `[louder]`, `[quietly]` or `[slower]`. There is no tag for a raised voice: rules that rarely err found only one in seven. This needs one voice per recording. With several people on one microphone the next speaker may simply have another voice. Whispering among other voices is not recognised.

With `--json` a finished recording also gets `tagged` (the text with tags), `sounds` (kind, start, end, confidence), `words` (with start and end) and `phrases` (all measured values). On a server with AVX2 the first costs 0.3% and the second 0.5% more processor time. In a live call `--sounds` costs 0.7% more (Xeon 6975P). The times of words, and with them the places of tags, are least sure in clips of a few seconds: in short clips from meetings 4 to 6% of the first words were more than 1 s off, against the times that a program for aligning found for a text written by people.

**Quill does not guess emotions so far.** A laugh or a louder voice can be heard and checked. For feelings we found no recordings of real, unacted speech with labels that may be used freely, and people often disagree about them. Before you infer them from these values, look at the law: in the European Union that is forbidden for people at work or in education, except for medical or safety reasons (AI Act, article 5(1)(f)). This is not legal advice.

## How it works

- **Weights** are stored with 4 or 8 bits and unpacked inside the inner loops. Inputs are rounded to 8 bits, with one scale for every 128 values, because some of them are far larger than the rest.
- **The packed file** is mapped into memory and used in place. Nothing is converted at the start. [FORMAT.md](FORMAT.md) describes it.
- **Live calls.** The model was trained on whole recordings. The lower half of its encoder runs while somebody speaks, in steps of about two seconds. When the speaker pauses, the upper half and the decoder run over the whole turn and write the final text. No training was needed. Every text is close to the one before it, so the decoder checks several tokens of that one in a single step. The words are exactly those it would write one by one.

- **Runaway repeats.** Rarely, the model stops listening and writes the same words until its limit. The decoder's attention shows that: it stays at sound it has already heard. When that goes on for longer than anybody could speak, Quill keeps the phrase once and goes on behind it. Real repeats stay as they are. On 3,068 test clips nothing changes.

## Tests

```sh
cargo test --release
```

Every fast kernel is compared with a slow, simple version, with random and with extreme values. `tests/*.py` compare whole transcripts and values inside the network with the original model; they need the model and reference data that are not in this repository.

## License

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model is by Cohere and Cohere Labs, also under Apache 2.0, and is not included here.
