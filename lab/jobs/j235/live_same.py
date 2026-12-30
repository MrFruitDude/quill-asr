"""Live texts with and without the network for sounds: live_same.py PLAIN.jsonl SOUNDS.jsonl SOUNDS_WITHOUT_EARLY_WORDS.jsonl ..."""
import collections
import json
import sys


def read(path):
    clips = collections.defaultdict(lambda: dict(early=[], final=None))
    for line in map(json.loads, open(path)):
        c = clips[line["file"]]
        if "at" in line:
            c["early"].append(line)
        else:
            c["final"] = line
    return clips


plain, heard, *late = [read(p) for p in sys.argv[1:]]
bad = tags = early = again = gone = missed = 0
text = lambda c: ([(e["at"], e["settled"], e["open"]) for e in c["early"]], c["final"]["text"], c["final"]["alarms"])
for f, a in plain.items():
    b = heard[f]
    s = b["final"]["sounds"]
    same = text(a) == text(b)
    sane = all(0 <= x["start"] < x["end"] <= b["final"]["seconds"] + 0.2 and 0.6 <= x["confidence"] <= 1 for x in s)
    # What nobody asked for on the way changes nothing at the end.
    others = [sounds[f]["final"]["sounds"] == s and sounds[f]["final"]["text"] == b["final"]["text"] for sounds in late]
    # Early words with a sound that is not there at the end, or that lack one which ended 2 s before.
    near = lambda x, v: any(x["kind"] == y["kind"] and x["start"] < y["end"] and x["end"] > y["start"] for y in v)
    gone += sum(not all(near(x, s) for x in e["sounds"]) for e in b["early"])
    missed += sum(not all(near(x, e["sounds"]) for x in s if x["end"] < e["at"] - 2) for e in b["early"])
    early += len(b["early"])
    tags += len(s)
    again += sum(e["sounds"] != [] for e in b["early"])
    if not (same and sane and all(others)):
        bad += 1
        print("clip", list(plain).index(f), dict(same=same, sane=sane, others=others))
print(len(plain), "clips,", early, "early texts,", again, "of them with sounds,", tags, "sounds at the end, of a network that knows nothing;", gone, "early texts with a sound that went away,", missed, "without one that was 2 s old")
print("FAILED" if bad else "passed")
sys.exit(bad > 0)
