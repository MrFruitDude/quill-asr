# Quill

Speech to text on a plain CPU, written in Rust. Quill runs the open model [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (456M parameters, 14 languages) with little processor time and memory, for finished recordings and for live calls.

No GPU, Python, BLAS or ONNX Runtime is needed to run it. The inner loops are Rust and a little assembly for AVX2 (Intel, AMD) and NEON (ARM, Apple).

**Early work.** Finished recordings work well. Live mode works, but does not reach its accuracy goal yet. There is no release and no ready-made 4-bit weights file. Options and file formats can still change.

Quill is an independent project. It is not made or endorsed by Cohere.

## Where it stands

Our own measurements from 28 December 2026, one thread, 4-bit weights. The Apple row comes from a benchmark of the whole program. The Intel row is the program's own timing on a busy machine and still has to be confirmed that way.

| 25 s recording | Speed, times real time | Peak memory, model included |
|---|---:|---:|
| Intel i5-8400 (AVX2, 2017) | 16.3 | 241 MB |
| Apple M1 | 23.9 | 250 MB |

Speed is seconds of audio per second of processor time. Only about 20 MB of the memory belongs to one process. The rest is the weights file, which several processes share.

**Accuracy.** On 496 public clips (one hour of meetings, calls, speeches and read sentences in English, French and Spanish) word error is 4.0% with 4-bit weights and 3.95% with the original at full precision. We used these clips while building Quill, so they are not an independent test. That one is still to come.

**Live mode.** On the same clips with a short pause around each one, the final texts have 4.3% word error. The original has 4.1% on the same sound. The processor time of a live call has not been measured at the speed of speech yet.

## Try it

You need Rust 1.98 or newer and about 1.5 GB of disk space for the model and the packed file.

```sh
git clone https://github.com/MrFruitDude/quill-asr && cd quill-asr
cargo build --release

# The model, 0.9 GB, from Cohere's page on Hugging Face (Apache 2.0)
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

`--bits 4` makes a smaller file, but by plain rounding. The numbers above come from 4-bit weights that were [fitted](tools/quantize/README.md), which takes a few extra steps for now.

Useful options:

| Option | |
|---|---|
| `--language en` | one of `ar de el en es fr it ja ko nl pl pt vi zh`, or `auto` |
| `--clean` | leaves out hesitations and repetitions |
| `--threads 4` | faster, at the price of more processor time in total |
| `--small` | Linux: a quarter of the resident memory. Weights that have done their part of a recording leave the process. The system can take them away under pressure anyway |
| `--together 1` | long recordings: less memory, more processor time |
| `--json`, `--profile` | details per recording, processor time per part |
| `--live` | plays recordings as live calls. Without recordings it serves calls over standard input and output, see [src/serve.rs](src/serve.rs) |

Run `quill --help` for all of them.

## How it works

- **Weights** are stored with 4 or 8 bits and unpacked inside the inner loops. Inputs are rounded to 8 bits, with one scale for every 128 values, because some of them are far larger than the rest.
- **The packed file** is mapped into memory and used in place. Nothing is converted at the start. [FORMAT.md](FORMAT.md) describes it.
- **Live calls.** The model was trained on whole recordings. The lower half of its encoder runs while somebody speaks, in steps of about two seconds. When the speaker pauses, the upper half and the decoder run over the whole turn and write the final text. No training was needed. Every text is close to the one before it, so the decoder checks several tokens of that one in a single step. The words are exactly those it would write one by one.

## Tests

```sh
cargo test --release
```

Every fast kernel is compared with a slow, simple version, with random and with extreme values. `tests/*.py` compare whole transcripts and values inside the network with the original model; they need the model and reference data that are not in this repository.

## License

Apache 2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). The model is by Cohere and Cohere Labs, also under Apache 2.0, and is not included here.
