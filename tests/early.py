"""early.py QUILL MODEL LANGUAGE CLIP.wav ... [-- quill options]: early words of live mode.

Checks that they never change the final text. Shows how many words of the last early text differ from the final one, which may go
on longer, and how often the early words started afresh. Clips of more than 10 s are the interesting ones. No packages needed.
"""
import json
import re
import subprocess
import sys

args = sys.argv[1:]
options = args[args.index("--") + 1 :] if "--" in args else []
quill, model, language, *clips = args[: args.index("--")] if "--" in args else args


def words(text):
    return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text.lower().replace("\u2019", "'"))


def differ(early, final):
    """The fewest words to change so that `early` becomes the beginning of `final`."""
    row = list(range(len(final) + 1))
    for i, a in enumerate(early, 1):
        new = [i]
        for j, b in enumerate(final, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (a != b)))
        row = new
    return min(row)


def live(*more):
    command = [quill, "--model", model, "--language", language, "--live", "--json", *options, *more, *clips]
    out = subprocess.run(command, stdout=subprocess.PIPE, check=True, text=True).stdout
    early, final = {c: [] for c in clips}, []
    for line in map(json.loads, out.splitlines()):
        if "at" in line:
            early[line["file"]].append(line)
        else:
            final.append(line["text"])
    assert len(final) == len(clips), f"{len(final)} texts for {len(clips)} clips"
    return early, final


early, final = live()
_, plain = live("--early", "off")
bad = off = count = 0
for clip, text, other in zip(clips, final, plain):
    shown = early[clip]
    if text != other:
        bad += 1
        print(f"{clip}: early words CHANGED the final text\n  with    {text}\n  without {other}")
    if not shown:
        print(f"{clip}: no early words")
        continue
    # What is settled only changes when the words start afresh.
    again = sum(not b["settled"].startswith(a["settled"]) for a, b in zip(shown, shown[1:]))
    last = words(shown[-1]["settled"] + shown[-1]["open"])
    d = differ(last, words(text))
    off, count = off + d, count + len(last)
    print(f"{clip}: {len(shown)} early texts, settled words replaced {again} times, last one {d} of {len(last)} words off")
print(f"all: {off} of {count} words of the last early texts differ" + (f", {bad} final texts CHANGED" if bad else ", final texts unchanged"))
sys.exit(bool(bad))
