"""A last look in the pause and one at the very end may differ, but only in what was still open: live_ends.py PAUSE.jsonl END.jsonl

Open are at most 3 s before the end of the sound, and the network for sounds looks 1.1 s ahead. Sounds that end earlier than that must be the same.
"""
import json
import sys

a, b = [{x["file"]: x for x in map(json.loads, open(p)) if "at" not in x} for p in sys.argv[1:]]
OPEN = 3.0 + 1.2 + 0.6  # and pauses inside a sound
bad = differ = compared = 0
for f in a:
    end = a[f]["seconds"] - OPEN
    early = [[x for x in c[f]["sounds"] if x["end"] < end] for c in (a, b)]
    compared += len(early[0])
    differ += a[f]["sounds"] != b[f]["sounds"]
    if early[0] != early[1]:
        bad += 1
        print("clip", list(a).index(f), early)
print(len(a), "clips,", differ, "with other sounds near the end,", compared, "earlier sounds compared,", bad, "clips where those differ")
print("FAILED" if bad else "passed")
sys.exit(bad > 0)
