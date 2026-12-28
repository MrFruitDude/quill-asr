"""Characters changed against fp32, and character error against the human text, per language: chars.py OUT.jsonl META.jsonl

For the languages that bench's word error does not cover. Case, punctuation and spaces do not count.
"""
import collections
import json
import sys
import unicodedata

import random


def clean(t):
    return [c for c in unicodedata.normalize("NFKC", t).casefold() if unicodedata.category(c)[0] in "LNM"]


def distance(a, b):
    if a == b:
        return 0
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


meta = {m["name"]: m for m in map(json.loads, open(sys.argv[2], encoding="utf-8"))}
base, mixes, size = {}, collections.OrderedDict(), {}
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if "summary" in r:
        size[r["summary"]] = r
    elif r["mix"] == "fp32":
        base[r["clip"]] = r["text"]
    else:
        mixes.setdefault(r["mix"], {})[r["clip"]] = r.get("text", base[r["clip"]])
names = sorted(base)
human = {k: clean(meta[k]["text"]) for k in names}
total = sum(map(len, human.values()))
b_err = {k: distance(human[k], clean(base[k])) for k in names}
langs = sorted({meta[k]["lang"] for k in names})
print(f"{len(names)} clips, {total} characters. fp32: character error {100 * sum(b_err.values()) / total:.2f}%\n")
print("| Mix | MB | Same text | Characters changed | Character error, difference to fp32 (95% interval) | Most changed languages |")
print("|---|---|---|---|---|---|")
rng = random.Random(1)
draws = [[rng.randrange(len(names)) for _ in names] for _ in range(2000)]
for mix, texts in mixes.items():
    ch = {k: distance(clean(base[k]), clean(texts[k])) for k in names}
    diff = [distance(human[k], clean(texts[k])) - b_err[k] for k in names]
    n = [len(human[k]) for k in names]
    boot = sorted(100 * sum(diff[i] for i in d) / sum(n[i] for i in d) for d in draws)
    by = collections.Counter()
    size_by = collections.Counter()
    for k in names:
        by[meta[k]["lang"]] += ch[k]
        size_by[meta[k]["lang"]] += len(human[k])
    worst = sorted(langs, key=lambda x: -by[x] / size_by[x])[:3]
    same = sum(texts[k] == base[k] for k in names)
    print(f"| {mix} | {size[mix]['mb']:.0f} | {same}/{len(names)} | {100 * sum(ch.values()) / total:.2f}% | "
          f"{100 * sum(diff) / total:+.2f} ({boot[50]:+.2f} to {boot[1949]:+.2f}) | "
          + ", ".join(f"{x} {100 * by[x] / size_by[x]:.1f}%" for x in worst) + " |")
