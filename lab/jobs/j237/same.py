"""The words with and without the second network, and whether tags and times make sense: same.py PLAIN.jsonl HEARD.jsonl ..."""
import json
import re
import sys

plain, *heard = [[json.loads(line) for line in open(p)] for p in sys.argv[1:]]
bad = 0
for run in heard:
    assert len(run) == len(plain)
    sounds = number = back = 0
    for a, b in zip(plain, run):
        squeeze = lambda t: re.sub(r"\s+", "", t)
        same = a["tokens"] == b["tokens"] and a["text"] == b["text"]
        tagless = squeeze(re.sub(r"\[(laughs|coughs|breaths|whispers|raises voice|louder|quietly|faster|slower)\]", "", b["tagged"])) == squeeze(a["text"])
        words = squeeze("".join(w["text"] for w in b["words"])) == squeeze(a["text"])
        times = all(0 <= w["start"] < w["end"] <= b["seconds"] + 0.5 for w in b["words"])
        inside = all(0 <= s["start"] < s["end"] <= b["seconds"] + 0.5 and 0.6 <= s["confidence"] <= 1 for s in b["sounds"])
        phrases = b.get("phrases", [])
        covered = [i for p in phrases for i in range(*p["words"])] == list(range(len(b["words"]) if phrases else 0))
        around = all(p["start"] - 0.01 <= w["start"] and w["end"] <= p["end"] + 0.01 for p in phrases for w in b["words"][slice(*p["words"])])
        sane = all(p["start"] < p["end"] and p["before"] >= 0 and 0 <= p["paused"] <= p["end"] - p["start"] + 0.01 for p in phrases)
        rising = all(x["start"] <= y["start"] for x, y in zip(b["words"], b["words"][1:]))
        back += sum(b["words"][i]["start"] < b["words"][i - 1]["start"] for i in range(1, len(b["words"])))
        number += len(phrases)
        sounds += len(b["sounds"])
        if not (same and tagless and words and times and inside and covered and around and sane and rising):
            bad += 1
            print("clip", plain.index(a), dict(same=same, tagless=tagless, words=words, times=times, inside=inside, covered=covered, around=around, sane=sane, rising=rising))
    print(len(run), "clips,", sounds, "sounds of a network that knows nothing,", number, "phrases,", back, "words that start before the one before them")
print("FAILED" if bad else "passed")
sys.exit(bad > 0)
