# Smaller weights for the small model

These scripts make the two weights files of [SpeedASR-v1-65M](https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M) that Quill was measured with. They fit the weights to 106 minutes of public English speech. Nothing is trained. No sound and no weights are in this repository.

| File | Size | Word errors, five public test sets | Behind the original, with the 95% range | sha256 |
|---|---|---|---|---|
| `small-q4.quill`, 4 bits | 36,263,312 bytes, 32.1 MB with `--shrink` | 7.41% | +0.12 (0.03 to 0.22) | `52e01458f3a5627f65be839603114983971e453372607835db1f620c678e54c9` |
| `small-q26.quill`, about 2.6 bits | 21,585,809 bytes | 7.62% | +0.33 (0.22 to 0.44) | `fcf845dd71f8b638d3c0c639c43f08819410fbe3d18c431491a162fd08ca7774` |
| *the original, for comparison* | 262 MB | 7.29% | | |

The word errors belong to exactly these two files. [A repeat](#will-it-be-the-same-file) gives a file that is very close, but not the same.

The second file is only smaller to keep and to send. Its numbers are 4-bit numbers that need fewer bits on average, so `--pack` makes the same kind of file from both, and both should run at the same speed (not measured side by side).

## What you need

Python 3.12, 1 GB of disk beside the Python packages, and Quill itself (`cargo build --release` in the main folder). `fit.py` takes about 8 GB of memory. No graphics card is used. On an Apple M4 Max all steps together take about 6 minutes, and fetching the sound (2 GB) about one. On cloud computers with 4 cores `fit.py` alone took 5 to 6 minutes. Nothing else should run beside it: many small steps wait for all cores.

```sh
cd tools/small
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu    # without this address, Linux also gets several GB for graphics cards
pip install numpy==2.6.0 soundfile==0.14.0 soxr==1.2.0 pyarrow==27.0.0 huggingface_hub==2.9.0
W=../../model/small && mkdir -p $W          # git leaves this folder out

U=https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/resolve/276f8857aecf2667740567c73c83d681501eb534
for f in pretrained.pt model_config.json tokens.txt; do curl -fL -o $W/$f $U/$f; done
shasum -a 256 $W/pretrained.pt              # b0475d24e50f810fbcf997e66061243a1fe212251f6d032457b2711641906c01

python get_clips.py $W/clips                # the sound, see below
```

## The 4-bit file

```sh
python fit.py $W $W/clips/fit.jsonl $W/fit4.pt --moments $W/moments.pt
python convert.py $W $W/fit4.pt $W/small-q4.quill --name fit4
```

`fit.py` goes through the network in the order of the sound. It rounds one matrix after another so that its outputs change as little as possible on this speech, always behind what is rounded already. The first stage, the joiner and the embedding keep 8 bits. `moments.pt` holds what it has seen of the inputs; the second file needs it.

## The 21.6 MB file

It needs `moments.pt` from the step before. The four steps in the middle have to be run in this order:

```sh
python matter.py $W $W/clips/fit.jsonl $W/matter.pt --minutes 50
python coarse.py $W - $W/first.pt --c 2e-4 --moments $W/moments.pt --matter $W/matter.pt
python matter.py $W $W/clips/fit.jsonl $W/matter-first.pt --minutes 50 --around $W/first.pt
python coarse.py $W - $W/q26.pt --bits 2.52 --moments $W/moments.pt --matter $W/matter-first.pt --rest --slim 4,8

python own.py convert $W $W/q26.pt $W/q26.quill --name q26
../../target/release/quill --model $W/q26.quill --shrink $W/small-q26.quill
```

1. `matter.py` measures how much each output of each matrix matters for the words: the mean square gradient of the model's own token probabilities.
2. `coarse.py` gives every row one step, as coarse as that row can bear. This first fit is only used for the next step.
3. `matter.py --around` measures the same again on that rounded model. Errors make each other larger, and the original model does not show that.
4. `coarse.py` makes the weights. `--bits 2.52` sets the size: it looks for the one constant `c` (it was 2.511e-4) that gives about so many bits for each large weight before the coder. `--rest` treats the first stage and the joiner in the same way, and `--slim 4,8` keeps fewer digits of the small tensors.
5. `--shrink` is an entropy coder, described in [FORMAT.md](../../FORMAT.md). It changes no number, and `--restore` gives back `q26.quill` byte for byte (sha256 `aa5ea791c9c265425628d92e770ed2e9b22ac99fab98745798eb19817dc5761d`).

Then pack either file once for your machine:

```sh
../../target/release/quill --model $W/small-q26.quill --pack $W/small-local.quill
```

## Will it be the same file?

No, but one of nearly the same quality. Floating-point sums come out a little differently on another kind of processor or with another version of `torch`, and a rounding that changes moves all that follow. The last two steps are almost exact. From our `q26.pt`, `own.py convert` and `--shrink` give the file with the checksum above again on the computer that made it. From our `fit4.pt`, `convert.py` gives all but 7 bytes on the other one: a few small numbers go through `exp` and `softmax` there, and their last digit can differ.

The steps for the 4-bit file were also repeated on clean Linux computers, an AMD EPYC 9V74 and an ARM Neoverse N2. They gave files of 32,113,828 and 32,114,092 bytes. In 40 clips with 676 words, 2 and 3 words were unlike those of the 32-bit model; with plain rounding (`--bits 4`) it was 49 and 48.

We repeated all steps from nothing on an Apple M4 Max with the versions above. Our 4-bit file had been made on an AMD EPYC 7B12 with `torch` 2.14.1, and our second file on the M4 from the `moments.pt` of that computer.

| | Same rounded values | Size with `--shrink` | Distance from the original | Word errors, 7,132 other clips | Against ours (95%) |
|---|---|---|---|---|---|
| *the original* | | | 0 | 9.02% | |
| 4 bits, ours | | 32,113,830 bytes | 0.087 | 9.03% | |
| 4 bits, repeated | 91% | 32,114,229 | 0.099 | 8.98% | -0.04 (-0.11 to +0.02) |
| 21.6 MB, ours | | 21,585,809 | 0.249 | 9.18% | |
| 21.6 MB, repeated from nothing | 82% | 21,603,407 | 0.240 | 9.26% | +0.08 (-0.02 to +0.19) |
| 21.6 MB, repeated from our `moments.pt` | 77% | 21,593,424 | 0.262 | 9.25% | +0.07 (-0.05 to +0.20) |

The distance says how far the probabilities of the next token move (KL divergence for one token, `distance.py`, 111 clips that were not in the fit). Smaller is better; plain rounding to 4 bits has 0.274. The words are those of 10.3 hours of English meetings, calls, talks and read speech that were not in the fit either, with the usual `--beam 4`. With `--beam 1` the repeated 4-bit file is 0.12 points better than ours, and the two others are 0.12 and 0.15 points worse. Our second file had been chosen among several sizes with the help of these clips, so a repeat can be expected to look a little worse on them.

The second file varies more because of `matter.py --around`. In the last repeat all rounded values of `first.pt` were the same and only a third of its steps differed a little, yet the average importance came out twice as large, probably because a few tokens that the rounded model finds very unlikely weigh so heavily. From the `first.pt` that we had used, the same computer gives our second file again, bit for bit. The table says that all this costs little quality.

**Random numbers.** Every start value is fixed in the code: `matter.py` draws its 50 minutes with 1 and its tokens with 5 (`torch`), `noisy.py` spoils clip number `i` with `1000 + i` (`numpy`). `fit.py` and `coarse.py` draw nothing.

## The sound

[`clips.tsv`](clips.tsv) lists the 583 clips: where each one starts in the public source, how long it is, and the checksum of its samples. `get_clips.py` fetches them and compares every sample. On ARM processors it says that 171 of the telephone clips differ in the last digit. That does no harm: the conversion from 8 to 16 kHz rounds a little differently there, by 1 of 32,768 in at most 0.04% of the samples. Any other difference is an error. Calls are checked while they are fetched, so if a file may have been damaged later, delete the folder `sound` and fetch again. All four sources are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Source | Clips | Minutes | What was taken |
|---|---|---|---|
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/), J. Carletta and others, University of Edinburgh and partners | 254 | 34 | turns of one person in meetings that the corpus marks as training; 190 from a microphone on the table, 64 from a headset |
| [Harper Valley](https://github.com/cricketclub/gridspace-stanford-harper-valley), M. Wu, J. Nafziger, A. Scodary, A. Maas, Gridspace and Stanford | 172 | 39 | played calls to a bank over a real telephone line, brought from 8 to 16 kHz |
| [LibriSpeech](https://www.openslr.org/12/), V. Panayotov, G. Chen, D. Povey, S. Khudanpur | 127 | 28 | books read aloud, `train-clean-100` and `train-clean-360` |
| [FLEURS](https://huggingface.co/datasets/google/fleurs), A. Conneau and others, Google | 30 | 5 | sentences read aloud, US English, training part |

None of it comes from a part that its makers keep for tests, and it shares no recording and no person known by name or number with the five test sets. Three of every four clips of read speech are spoiled on the fly by `noisy.py`, as in a room, over a telephone or in noise, so that the fit hears such sound too. No recording of noise is used.

## The files here

| File | |
|---|---|
| `zipformer.py` | the network and its search in plain PyTorch |
| `get_clips.py`, `clips.tsv` | the sound for the fit |
| `fit.py`, `fewer.py`, `noisy.py` | rounding to 4 bits, or to a plan of bits |
| `matter.py`, `coarse.py` | what matters for the words, and one step for each row by it |
| `convert.py`, `own.py` | the portable file; `own.py` runs `convert.py`, `distance.py` and `texts.py` with the fits of `coarse.py` |
| `distance.py` | how far a fit moves the probabilities on other clips |
| `check.py`, `values.py` | is `zipformer.py` right? Compares it with the published ONNX files and writes values for the Rust engine |
| `texts.py`, `theirs.py`, `hard.py` | texts of whole test sets, and harder clips for a fit or a test; they need lists of test sets that are not in this repository |
