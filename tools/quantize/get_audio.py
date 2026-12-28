"""Calibration audio, never used for a score: FLEURS dev (14 languages) and LibriSpeech dev-clean.

Streams the archives and stops as soon as enough clips are in, so only a small part is downloaded.
Usage: get_audio.py OUT_DIR
Writes OUT_DIR/wav/*.wav (16 kHz, 16 bit) and OUT_DIR/meta.jsonl. Splits:
  calib  fits the weights (statistics, GPTQ)
  probe  20 clips for the cheap sensitivity measure
  lang   text check per language
"""
import csv
import io
import json
import os
import re
import sys
import tarfile
import urllib.request

import numpy as np
import soundfile as sf

OUT = sys.argv[1]
os.makedirs(f"{OUT}/wav", exist_ok=True)
F = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
LANGS = {"ar_eg": "ar", "de_de": "de", "el_gr": "el", "en_us": "en", "es_419": "es", "fr_fr": "fr", "it_it": "it",
         "ja_jp": "ja", "ko_kr": "ko", "nl_nl": "nl", "pl_pl": "pl", "pt_br": "pt", "vi_vn": "vi", "cmn_hans_cn": "zh"}
N_CALIB, N_PROBE, N_LANG = 5, 1, 10
meta = []


def save(name, blob, **kw):
    x, sr = sf.read(io.BytesIO(blob), dtype="float32", always_2d=True)
    assert sr == 16000, sr
    x = x.mean(1)
    if not 3.0 <= len(x) / sr <= 25.0:
        return None
    path = f"{OUT}/wav/{name}.wav"
    sf.write(path, np.clip(x, -1, 1), sr, subtype="PCM_16")
    meta.append(dict(name=name, seconds=round(len(x) / sr, 3), **kw))
    return True


def split(i, sizes):
    for s, n in sizes:
        if i < n:
            return s
        i -= n


for cfg, lang in LANGS.items():
    tsv = urllib.request.urlopen(f"{F}/{cfg}/dev.tsv", timeout=60).read().decode("utf-8")
    text = {r[1]: (r[0], r[2]) for r in csv.reader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)}
    sizes = [("probe", N_PROBE), ("calib", N_CALIB), ("lang", N_LANG)]
    i, seen = 0, set()
    with urllib.request.urlopen(f"{F}/{cfg}/audio/dev.tar.gz", timeout=60) as r:
        with tarfile.open(fileobj=r, mode="r|gz") as t:
            for m in t:
                fn = os.path.basename(m.name)
                # one reading per sentence, so calibration and check never share a text
                if fn not in text or text[fn][0] in seen:
                    continue
                if save(f"fleurs-{lang}-{i:02d}", t.extractfile(m).read(), lang=lang, text=text[fn][1],
                        source=f"fleurs/{cfg}/dev/{fn}", split=split(i, sizes)):
                    seen.add(text[fn][0])
                    i += 1
                if i == sum(n for _, n in sizes):
                    break
    print(cfg, i, flush=True)

# LibriSpeech dev-clean: two clips from each of the 40 speakers. One goes to calib or probe, the other to lang (English).
per, trans, blobs = {}, {}, {}
with urllib.request.urlopen("https://www.openslr.org/resources/12/dev-clean.tar.gz", timeout=60) as r:
    with tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            fn = os.path.basename(m.name)
            if fn.endswith(".trans.txt"):
                for line in t.extractfile(m).read().decode().splitlines():
                    k, s = line.split(" ", 1)
                    trans[k] = s
            g = re.match(r"(\d+)-(\d+)-\d+\.flac$", fn)
            if g and per.get(g[1], 0) < 2 and 90_000 < m.size < 400_000:
                blobs[fn[:-5]] = t.extractfile(m).read()
                per[g[1]] = per.get(g[1], 0) + 1
seen = {}
spk = 0
for k in sorted(blobs):
    s = k.split("-")[0]
    seen[s] = seen.get(s, 0) + 1
    if seen[s] == 1:
        spk += 1
        sp = "probe" if spk <= 6 else "calib"
    else:
        sp = "lang"
    save(f"ls-{k}", blobs[k], lang="en", text=trans[k], source=f"librispeech/dev-clean/{k}", split=sp)

with open(f"{OUT}/meta.jsonl", "w") as f:
    for m in meta:
        f.write(json.dumps(m, ensure_ascii=False) + "\n")
tot = {}
for m in meta:
    a = tot.setdefault(m["split"], [0, 0.0])
    a[0] += 1
    a[1] += m["seconds"]
print(tot)
