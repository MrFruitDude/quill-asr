"""Test clips of the published model, with the original code in f32 and with this program.

same_tokens.py list SAMPLES.json CLIPS OUT.jsonl           the clips, after a check of their fingerprints
same_tokens.py compare LIST.jsonl REFERENCE.jsonl OURS.jsonl SAMPLES.json MODE    prints counts, never a text. Exit code 1 if tokens differ
"""
import hashlib
import json
import sys
from pathlib import Path

if sys.argv[1] == "list":
    samples, clips, out = json.load(open(sys.argv[2]))["samples"], Path(sys.argv[3]), open(sys.argv[4], "w")
    for s in samples:
        path = clips / Path(s["audio"]).name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == s["audio_sha256"], path.name
        out.write(json.dumps({"id": path.stem, "path": str(path), "language": s["language"]}) + "\n")
    print(len(samples), "clips, all as published")
    sys.exit()

listing, reference, ours, samples, mode = sys.argv[2:7]
read = lambda path: [json.loads(line) for line in open(path) if line.startswith("{")]  # noqa: E731
want = {r["id"]: r for r in read(reference) if r["mode"] == mode}
got = {Path(r["file"]).stem: r for r in read(ours)}
published = {Path(s["audio"]).stem: s["outputs"][mode]["transcript"] for s in json.load(open(samples))["samples"]}
same = 0
for clip in (r["id"] for r in read(listing)):
    if clip not in want:
        continue
    a, b = want[clip]["tokens"], got[clip]["tokens"]
    same += a == b
    if a != b:
        a, b = sum(a, []), sum(b, [])
        at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        print(f"  {clip}: {len(a)} and {len(b)} tokens, different from {at} on")
texts = [sum(" ".join(rows[c]["text"].split()) == " ".join(t.split()) for c, t in published.items() if c in rows) for rows in (want, got)]
print(f"{mode}: {same} of {len(want)} clips have the same tokens as the original code in f32")
print(f"{mode}: like the texts published with the model: original code {texts[0]}, this program {texts[1]}")
sys.exit(same != len(want) or not want)
