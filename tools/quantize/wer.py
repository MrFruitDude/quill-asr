"""Word error per source with paired intervals and error kinds: wer.py SCORE.py SET OUT.jsonl

Normalizer and alignment are those of a separate score.py, which is loaded from SCORE.py. OUT.jsonl comes from run.py.
"""
import json
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

import numpy as np

path, set_name, out = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3]
text = path.read_text()
assert text.rstrip().endswith("\nmain()")
score = {"__file__": str(path), "__name__": "score"}
exec(compile(text.rstrip()[: -len("main()")], str(path), "exec"), score)

clips = [json.loads(x) for x in open(score["ROOT"] / "sets" / set_name / "manifest.jsonl", encoding="utf-8")]
base, mixes, info = {}, OrderedDict(), {}
for line in open(out, encoding="utf-8"):
    r = json.loads(line)
    if "summary" in r:
        info[r["summary"]] = r
    elif r["mix"] == "fp32":
        base[r["clip"]] = r["text"]
    else:
        mixes.setdefault(r["mix"], {})[r["clip"]] = r.get("text", base[r["clip"]])


def source(m):
    if "leaderboard" in m["source"]:
        return m["source"].split("/")[1].replace("_cleaned", "").replace("_aa", "")
    return "fleurs-" + m["language"]


def count(ref, hyp, lang):
    """words, substitutions, deletions, insertions; the same calls as score.errors"""
    fn = score["english"] if lang == "en" else score["basic"]
    r, h = fn(ref).split(), fn(hyp).split()
    if not r:
        return 0, 0, 0, 0
    d = score["edit_distance"](r, h, merge_compounds=True) if lang == "en" else score["edit_distance"](r, h)
    assert d["total"] == d["sub"] + d["del"] + d["ins"]
    assert (d["total"], len(r)) == tuple(score["errors"](ref, hyp, lang))
    return len(r), d["sub"], d["del"], d["ins"]


def table(texts):
    return np.array([count(m["text"], texts[m["id"]], m["language"]) for m in clips], float)


b = table(base)
groups = [source(m) for m in clips]
names = sorted(set(groups))
rng = np.random.default_rng(20261228)
rows = {g: np.array([i for i, x in enumerate(groups) if x == g]) for g in names}
rows["ALL"] = np.arange(len(clips))
draws = {g: i[rng.integers(0, len(i), (10000, len(i)))] for g, i in rows.items()}
same = lambda a, c: " ".join(a.split()) == " ".join(c.split())

print(f"{len(clips)} clips, {b[:, 0].sum():.0f} words. Difference to fp32 in points, 95% paired bootstrap over clips.\n")
print("| Source | Clips | Words | fp32 | " + " | ".join(f"{m} ({info[m]['mb']:.0f} MB)" for m in mixes) + " |")
print("|" + "---|" * (4 + len(mixes)))
t = {m: table(x) for m, x in mixes.items()}
for g, i in rows.items():
    n = b[i, 0].sum()
    line = f"| {g} | {len(i)} | {n:.0f} | {100 * b[i, 1:].sum() / n:.2f} |"
    for m in mixes:
        d = (t[m][:, 1:] - b[:, 1:]).sum(1)
        boot = 100 * d[draws[g]].sum(1) / b[:, 0][draws[g]].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        line += f" {100 * d[i].sum() / n:+.2f} ({lo:+.2f} to {hi:+.2f}) |"
    print(line)
print("\n| Mix | KL | Tokens changed | Identical text | Clips better / worse | Substitutions | Deletions | Insertions |")
print("|---|---|---|---|---|---|---|---|")
print(f"| fp32 | | | | | {b[:, 1].sum():.0f} | {b[:, 2].sum():.0f} | {b[:, 3].sum():.0f} |")
for m, x in mixes.items():
    d = t[m] - b
    e = d[:, 1:].sum(1)
    s = info[m]
    print(f"| {m} | {s['kl']:.5f} | {s['flips']}/{s['tokens']} | {sum(same(x[k], base[k]) for k in base)}/{len(clips)} | "
          f"{(e < 0).sum()} / {(e > 0).sum()} | {d[:, 1].sum():+.0f} | {d[:, 2].sum():+.0f} | {d[:, 3].sum():+.0f} |")
for m, x in mixes.items():
    e = (t[m] - b)[:, 1:].sum(1)
    print(f"\nWorst for {m}:")
    for i in np.argsort(-e)[:6]:
        if e[i] > 0:
            k = clips[i]["id"]
            print(f"- {k} {e[i]:+.0f} words\n  human: {clips[i]['text']}\n  fp32:  {base[k]}\n  mix:   {x[k]}")
