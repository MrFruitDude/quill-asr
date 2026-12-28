"""Replace the en, fr and es FLEURS clips of the splits `calib` and `lang`: fix_audio.py DATA_DIR

The `practice` set of `bench` takes the first sentences of the same dev archives, so the first download overlapped it.
This skips the first 60 sentences of each archive (practice uses about 30) and takes later ones.
"""
import csv
import io
import json
import os
import sys
import tarfile
import urllib.request

import numpy as np
import soundfile as sf

OUT = sys.argv[1]
F = "https://huggingface.co/datasets/google/fleurs/resolve/main/data"
meta = [json.loads(x) for x in open(f"{OUT}/meta.jsonl")]
keep = [m for m in meta if m["split"] == "probe" or not m["name"].startswith(("fleurs-en-", "fleurs-fr-", "fleurs-es-"))]
for cfg, lang in (("en_us", "en"), ("fr_fr", "fr"), ("es_419", "es")):
    tsv = urllib.request.urlopen(f"{F}/{cfg}/dev.tsv", timeout=60).read().decode("utf-8")
    text = {r[1]: (r[0], r[2]) for r in csv.reader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)}
    seen, i = [], 0
    with urllib.request.urlopen(f"{F}/{cfg}/audio/dev.tar.gz", timeout=60) as r, tarfile.open(fileobj=r, mode="r|gz") as t:
        for m in t:
            fn = os.path.basename(m.name)
            if fn not in text or text[fn][0] in seen:
                continue
            seen.append(text[fn][0])
            if len(seen) <= 60:
                continue
            x, sr = sf.read(io.BytesIO(t.extractfile(m).read()), dtype="float32", always_2d=True)
            x = x.mean(1)
            if not 3.0 <= len(x) / sr <= 25.0:
                continue
            name = f"fleurs-{lang}-{100 + i}"
            sf.write(f"{OUT}/wav/{name}.wav", np.clip(x, -1, 1), sr, subtype="PCM_16")
            keep.append(dict(name=name, seconds=round(len(x) / sr, 3), lang=lang, text=text[fn][1], sentence=text[fn][0],
                             source=f"fleurs/{cfg}/dev/{fn}", split="calib" if i < 5 else "lang"))
            i += 1
            if i == 15:
                break
    print(cfg, i, "clips after", len(seen), "sentences", flush=True)
with open(f"{OUT}/meta.jsonl", "w") as f:
    for m in keep:
        f.write(json.dumps(m, ensure_ascii=False) + "\n")
tot = {}
for m in keep:
    a = tot.setdefault(m["split"], [0, 0.0])
    a[0] += 1
    a[1] += m["seconds"]
print(tot)
