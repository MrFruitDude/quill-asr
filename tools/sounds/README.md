# The small network for sounds

**On trial, made for meetings.** `quill --sounds FILE` reads a second network of 1.1 MB. It looks at what the encoder has computed after layers 3 and 6, and marks laughs and coughs. This folder holds the step that writes the file: `export.py RUN.pt RULES.json OUT.safetensors`. The trained file is `sounds.safetensors`, for Nano:

```sh
quill --model nano-local.quill --language en --sounds tools/sounds/sounds.safetensors recording.wav
```

## What it can do

Trained once, thresholds set on other recordings, then one test on people and meetings that it had never heard, with the real program and 4-bit weights. A tag is right if it lies at a mark by a person (within 0.5 s, at least half of it within 1 s), and every mark needs a tag of its own. The range holds 95% when the recordings are drawn again. Of the two last columns, the first counts every tag that is wrong. The second leaves out those within 5 s of a mark: they often belong to a real laugh, only at the wrong place.

| | Hours | Precision | Recall | F1 | Wrong tags in 10 minutes | Of them far from any mark |
|---|---:|---:|---:|---:|---:|---:|
| Laughs, AMI meetings, headsets | 12.3 | 0.87 | 0.60 | 0.71 (0.69 to 0.74) | 1.8 | 1.1 |
| Laughs, the same with one microphone on the table | 12.3 | 0.88 | 0.55 | 0.68 (0.65 to 0.71) | 1.6 | 0.9 |
| Laughs, ICSI meetings | 11.0 | 0.86 | 0.63 | 0.73 (0.67 to 0.77) | 1.3 | 1.1 |
| **Laughs, NOTSOFAR-1, a corpus it was not trained on** | 11.1 | 0.25 | 0.49 | **0.33** (0.27 to 0.39) | **12.3** | 11.8 |
| Coughs, AMI, headsets | 12.3 | 0.67 | 0.48 | 0.56 (0.51 to 0.62) | 0.6 | 0.6 |
| Coughs, ICSI | 11.0 | 0.34 | 0.51 | 0.40 (0.20 to 0.55) | 1.1 | 1.1 |

In 4.3 hours of read speech in 14 languages it set no tag for a laugh or a cough. Of 316 captions in other languages that say only "laughter", it tagged 79%, and 1.8% of 2,325 other clips.

So it can be trusted in recordings like those it knows, and not yet in others. Nobody has checked whether some of the false laughs in NOTSOFAR-1 are real ones that were not written down.

## How it is made

- **Network:** the rows of the two layers, a linear step to 96 values, three convolutions over time (5 taps, 1, 2 and 4 frames apart) that are added up, one number for every kind. It sees 1.1 s to each side.
- **Speech with marks:** [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) and [ICSI](https://groups.inf.ed.ac.uk/ami/icsi/) meetings, both CC BY 4.0, 122 hours, and 23 hours of AMI again with a microphone on the table. Marks without a length, and marks of which only the place in a sentence is known, say that there is a sound somewhere in a stretch of time.
- **Single sounds** mixed into speech of 14 languages from [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0): clips of [FSD50K](https://zenodo.org/records/4060432) that are CC0 or CC BY, and coughs of [COUGHVID](https://zenodo.org/records/7024894) (CC BY 4.0).

`sounds.safetensors` is under the Apache License 2.0 like the rest. It was trained on the sources above; [CREDITS.md](CREDITS.md) names the makers of the CC BY clips. None of their sound is in it. If you train your own, name them too.
