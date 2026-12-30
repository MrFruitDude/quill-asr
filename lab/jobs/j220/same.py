"""The words with and without the second network, and whether tags and times make sense: same.py PLAIN.jsonl HEARD.jsonl ..."""
import json
import re
import sys

plain, *heard = [[json.loads(line) for line in open(p)] for p in sys.argv[1:]]
bad = 0
for run in heard:
    assert len(run) == len(plain)
    sounds = 0
    for a, b in zip(plain, run):
        squeeze = lambda t: re.sub(r"\s+", "", t)
        same = a["tokens"] == b["tokens"] and a["text"] == b["text"]
        tagless = squeeze(re.sub(r"\[(laughs|coughs|breaths|whispers|raises voice|louder|quietly|faster|slower)\]", "", b["tagged"])) == squeeze(a["text"])
        words = squeeze("".join(w["text"] for w in b["words"])) == squeeze(a["text"])
        times = all(0 <= w["start"] < w["end"] <= b["seconds"] + 0.5 for w in b["words"])
        inside = all(0 <= s["start"] < s["end"] <= b["seconds"] + 0.5 and 0.6 <= s["confidence"] <= 1 for s in b["sounds"])
        sounds += len(b["sounds"])
        if not (same and tagless and words and times and inside):
            bad += 1
            print("clip", plain.index(a), dict(same=same, tagless=tagless, words=words, times=times, inside=inside))
    print(len(run), "clips,", sounds, "sounds of a network that knows nothing")
print("FAILED" if bad else "passed")
sys.exit(bad > 0)
