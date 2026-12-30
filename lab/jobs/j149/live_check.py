"""How far the texts of live calls are from those of the finished recordings: live_check.py PROGRAM CLIPS_FOLDER CLIPS.json NAME=MODEL ...

Counts only, never a text. A word that is missing, added or other is one difference, without case and punctuation; Chinese and Japanese go by
character."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

program, folder, listing, *models = sys.argv[1:]
clips = json.loads(Path(listing).read_text())


def words(text, language):
    text = re.sub(r"[^\w\s']", " ", text.lower())
    return list(text.replace(" ", "")) if language in ("zh", "ja") else text.split()


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1]


def run(model, live):
    command = [program, "--model", model, "--json", "--threads", "4"] + (["--live", "--early", "off"] if live else [])
    for clip in clips:
        command += ["--language", clip["lang"], f"{folder}/{clip['file']}"]
    began = time.monotonic()
    done = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=True)
    rows = [json.loads(line) for line in done.stdout.splitlines()]
    return {Path(r["file"]).name: r for r in rows if "text" in r}, time.monotonic() - began


for model in models:
    name, model = model.split("=", 1)
    (whole, a), (live, b) = run(model, False), run(model, True)
    kinds = {}
    for clip in clips:
        f, language = clip["file"], clip["lang"]
        want, got = words(whole[f]["text"], language), words(live[f]["text"], language)
        kind = kinds.setdefault("English" if language == "en" else "other languages", [0, 0, 0, 0])
        d = distance(want, got)
        for i, x in enumerate((d, len(want), d == 0, 1)):
            kind[i] += x
    for kind, (d, n, same, count) in kinds.items():
        print(f"{name}, {kind}: {d} of {n} words differ ({100 * d / n:.2f}%), {same} of {count} clips the same")
    print(f"{name}: {sum(r['alarms'] for r in live.values())} full passes were needed; {a:.0f} s finished, {b:.0f} s live", flush=True)
