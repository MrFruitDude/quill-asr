"""The clips a mix changes most: worst.py OUT.jsonl META.jsonl MIX [N]"""
import collections
import json
import sys

meta = {m["name"]: m for m in map(json.loads, open(sys.argv[2], encoding="utf-8"))}
base, got, changed = {}, {}, collections.Counter()
for line in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(line)
    if "summary" in r:
        continue
    if r["mix"] == "fp32":
        base[r["clip"]] = r["text"]
        continue
    t = r.get("text", base[r["clip"]])
    if len(set(t) ^ set(base[r["clip"]])) or t != base[r["clip"]]:
        changed[r["clip"]] += 1
    if r["mix"] == sys.argv[3]:
        got[r["clip"]] = t


def gap(k):
    a, b = base[k], got[k]
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    j = 0
    while j < min(len(a), len(b)) - i and a[-1 - j] == b[-1 - j]:
        j += 1
    return max(len(a), len(b)) - i - j


for k in sorted(got, key=gap, reverse=True)[:int(sys.argv[4]) if len(sys.argv) > 4 else 4]:
    if base[k] != got[k]:
        print(f"{k} (changed by {changed[k]} mixes)\n  human {meta[k]['text']}\n  fp32  {base[k]}\n  mix   {got[k]}")
print("clips changed by more than half of the mixes:", [k for k, n in changed.items() if n > 9])
