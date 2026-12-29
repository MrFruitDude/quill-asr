# Smaller weights

These scripts fit 4-bit weights to a little public speech, measure what that does to the words, and write the file that `quill` packs. Nothing is trained.

They need Python 3.12, `torch`, `numpy` and `soundfile`, the model folder from the main README, about 4 GB of memory and 2 GB of disk. An Apple GPU is used if there is one. Run them from this folder:

```sh
python get_audio.py data && python fix_audio.py data     # public clips from FLEURS and LibriSpeech
python fit.py ../../model data/meta.jsonl fit            # 4- and 5-bit weights
python plans.py .                                        # the mixes, texts.json among them
python convert.py ../../model texts.json all4 nano-4bit-portable.quill --fit fit
../../target/release/quill --model nano-4bit-portable.quill --pack ../../nano-4bit.quill
```

`run.py` measures a mix before it is converted. It computes with exactly the rounding of the Rust kernels, and saves after every step, so that it can go on after a stop.

| File | |
|---|---|
| `qsim.py` | the model in PyTorch with the rounding of the kernels |
| `fit.py`, `test_fit.py` | fitting (GPTQ), and a small check of it |
| `run.py`, `plans.py` | measuring mixes of 4, 5, 6 and 8 bits |
| `convert.py` | writes the portable file of [FORMAT.md](../../FORMAT.md) |
| `chars.py`, `wer.py`, `export.py`, `compare_ref.py`, `worst.py` | reading the results |
| `turn.py` | saving safely, and limits for memory and disk |

`wer.py`, `export.py` and `compare_ref.py` work together with scoring code and reference texts that are not in this repository yet.
