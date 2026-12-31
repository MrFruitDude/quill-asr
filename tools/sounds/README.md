# The small network for sounds

**On trial, made for meetings.** `quill --sounds FILE` reads a second network of 1.1 MB. It looks at what the encoder has computed after layers 3 and 6, and marks laughs and coughs. This folder holds the step that writes the file: `export.py RUN.pt RULES.json OUT.safetensors`. The trained file is `sounds.safetensors`, for Nano:

```sh
quill --model nano-local.quill --language en --sounds tools/sounds/sounds.safetensors recording.wav
```

## What it can do

Thresholds were set on other recordings and fixed before the test. Then came one test on people and recordings that it had never heard, on what the encoder gives in the real program with 4-bit weights, and with the same steps after it.

**This file was picked after the test.** The one named beforehand did better on SBCSAE (F1 0.67, 1.7 wrong tags in 10 minutes), but was worse on AMI meetings (0.68, table microphone 0.63). This one was the plain variant beside it. **It is a trade against the file before it:** clearly fewer wrong tags for some laughs missed. On SBCSAE wrong tags fall by about half (5.7 to 2.7 in 10 minutes) and recall from 0.68 to 0.58, with the same F1. On CHiME-6 they fall by about a fifth (7.6 to 6.2) and recall from 0.78 to 0.71, F1 from 0.75 to 0.73. On AMI and ICSI meetings F1 stays within 0.01.

A tag is right if it lies at a mark by a person (within 0.5 s, at least half of it within 1 s), and every mark needs a tag of its own. The range holds 95% when the recordings are drawn again. Of the two last columns, the first counts every tag that is wrong. The second leaves out those within 5 s of a mark: they often belong to a real laugh, only at the wrong place. It counts per 10 minutes without a mark nearby, so it can be the larger one where people laugh a lot.

| | Hours | Precision | Recall | F1 | Wrong tags in 10 minutes | Of them far from any mark |
|---|---:|---:|---:|---:|---:|---:|
| Laughs, AMI meetings, headsets | 12.3 | 0.87 | 0.59 | 0.70 (0.67 to 0.73) | 1.8 | 1.1 |
| Laughs, the same with one microphone on the table | 12.3 | 0.88 | 0.54 | 0.67 (0.64 to 0.70) | 1.5 | 0.9 |
| Laughs, ICSI meetings | 11.0 | 0.84 | 0.65 | 0.73 (0.68 to 0.77) | 1.6 | 1.4 |
| **Laughs, SBCSAE, everyday conversations, a corpus it was not trained on** | 23.3 | 0.75 | 0.58 | **0.65** (0.62 to 0.69) | 2.7 | 2.5 |
| Laughs, DiPCo, three dinner parties, worn microphones | 2.1 | 0.63 | 0.78 | 0.69 (0.48 to 0.77) | 6.8 | 8.0 |
| Laughs, the same with one microphone on the table | 2.1 | 0.59 | 0.86 | 0.70 (0.51 to 0.76) | 8.6 | 9.5 |
| Laughs, CHiME-6, two other dinner parties, one microphone in the room | 5.2 | 0.76 | 0.71 | 0.73 (0.69 to 0.76) | 6.2 | 6.8 |
| *CHiME-6 again, with the file before this one* | 5.2 | 0.72 | 0.78 | 0.75 (0.71 to 0.78) | 7.6 | 6.9 |
| Coughs, AMI, headsets | 12.3 | 0.68 | 0.52 | 0.59 (0.51 to 0.68) | 0.7 | 0.6 |
| Coughs, ICSI | 11.0 | 0.33 | 0.55 | 0.41 (0.25 to 0.53) | 1.2 | 1.2 |
| Coughs, SBCSAE | 23.3 | 0.31 | 0.52 | 0.39 (0.28 to 0.48) | 1.4 | 1.4 |

SBCSAE marks only the phrase in which somebody laughs, so a tag anywhere in that phrase is right. DiPCo has only 2.1 hours, and in two of its three recordings only one person's microphone is available.

CHiME-6 was measured by somebody else, after this file was picked, with the real program, on two recordings named beforehand. Its marks say only that somebody laughed during an utterance, and they were made from microphones that people wore, while the program heard one in the room. The range comes from stretches of 5 minutes drawn again. The test had already seen dinner parties in DiPCo, with other people.

On NOTSOFAR-1, short meetings on conference devices, it reaches F1 0.37 (precision 0.51, recall 0.29) with 2.4 wrong tags in 10 minutes. It was not trained on that corpus, but its threshold was chosen with it, so this is no test. In other languages than English, laughs have only been measured on an hour of captioned videos.

In 1.6 hours of read speech and speeches in 14 languages it set no tag for a laugh or a cough; for most languages that is only 2 to 4 minutes. Most of it comes from the `dev` part of FLEURS. Neither this network nor its thresholds were chosen with that part, but it was the speech in mixed scenes that were scored while the network was made, and the `train` part was the speech into which single sounds were mixed for the training. So this is no test on unknown speech.

So it can be trusted most in meetings. In everyday conversations it finds nearly as many laughs, with more wrong tags, and at a noisy table with many more.

## In live calls

**Measured with the file before this one.** Nobody has measured the present one in live calls.

Every second meeting of the same test, against the marks by people. The meetings are of the same kind as those of the training, with other people. Each was played as one endless turn, not as a call with turns.

| | Hours | Laughs found | In the finished recording | Wrong tags in 10 minutes | Half are known after | 90% after | Taken back |
|---|---:|---:|---:|---:|---:|---:|---:|
| AMI meetings | 5.9 | 56% | 61% | 1.7 | 1.5 s | 2.6 s | 24 of 546 |
| ICSI meetings | 5.8 | 56% | 59% | 1.4 | 1.6 s | 2.7 s | 13 of 306 |
| AMI, early words every 0.96 s instead of 1.92 s | 1.9 | 53% | 62% | 1.2 | 1.0 s | 1.6 s | 5 of 128 |

- **Seconds** count only laughs that were found and that people had marked with a beginning and an end (326 in AMI and 179 in ICSI), in the time of the call. Computing comes on top.
- **Laughing while speaking** counts neither way. Counted as wrong, and with a mark of its own for every tag, the wrong tags are 2.2 (AMI) and 1.8 (ICSI) in 10 minutes.
- **Taken back:** about half of the laughs that were shown and taken back were real.
- **Coughs** are taken back more often (16%) and are not reliable live.

## How it is made

- **Network:** the rows of the two layers, a linear step to 96 values, three convolutions over time (5 taps, 1, 2 and 4 frames apart) that are added up, one number for every kind. It sees 1.1 s to each side.
- **Speech with marks:** [AMI](https://groups.inf.ed.ac.uk/ami/corpus/) and [ICSI](https://groups.inf.ed.ac.uk/ami/icsi/) meetings, both CC BY 4.0, 122 hours, 24 hours of AMI again with a microphone on the table, and 25 hours of both changed as rooms, telephones, small devices and noise suppressors change sound. Marks without a length, and marks of which only the place in a sentence is known, say that there is a sound somewhere in a stretch of time.
- **Videos with captions** by hand that name laughter, applause or music: 9 hours from 310 YouTube videos in 14 languages, from [YODAS](https://huggingface.co/datasets/espnet/yodas) (CC BY 3.0, as the uploaders marked their videos; nobody has checked whether every uploader had the right to do so).
- **Single sounds** mixed into speech of 14 languages from [FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0): clips of [FSD50K](https://zenodo.org/records/4060432) that are CC0 or CC BY, and coughs of [COUGHVID](https://zenodo.org/records/7024894) (CC BY 4.0).

`sounds.safetensors` is under the Apache License 2.0 like the rest. It was trained on the sources above; [CREDITS.md](CREDITS.md) names the makers of the CC BY clips and links the videos. None of their sound is in it. If you train your own, name them too.
